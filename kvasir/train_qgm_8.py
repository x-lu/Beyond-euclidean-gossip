import os, random, argparse, time, math, json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# pip install git+https://github.com/mkisantal/backboned-unet.git
from backboned_unet import Unet


# ====================== Dist utils ======================
def setup_dist(backend="nccl"):
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank, local_rank

def is_main(): return dist.get_rank() == 0

def build_pair_groups(world):
    assert world % 2 == 0
    even_pairs = [(i, i+1) for i in range(0, world, 2)]
    odd_pairs  = [((i+1) % world, (i+2) % world) for i in range(0, world, 2)]
    groups = {"even": {}, "odd": {}}
    for a, b in even_pairs:
        g = dist.new_group([a, b]); groups["even"][a] = g; groups["even"][b] = g
    for a, b in odd_pairs:
        g = dist.new_group([a, b]); groups["odd"][a]  = g; groups["odd"][b]  = g
    return groups

@torch.no_grad()
def remote_gossip_avg_params(model, group):
    flat = parameters_to_vector([p.data for p in model.parameters()]).contiguous()
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    flat.mul_(0.5)
    vector_to_parameters(flat, [p.data for p in model.parameters()])

@torch.no_grad()
def broadcast_parameters_from_rank0(model):
    for p in model.parameters():
        dist.broadcast(p, src=0)


# ====================== Dataset ======================
def assert_kvasir_structure(root: Path):
    imgd, mskd = root/"images", root/"masks"
    assert imgd.exists() and mskd.exists(), \
        f"Expected {root}/images and {root}/masks to exist. Got: images={imgd.exists()} masks={mskd.exists()}"

def resize_image_and_mask(img: np.ndarray, msk: np.ndarray, size: int):
    img_res = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    msk_res = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
    return img_res, msk_res

def to_tensor(img: np.ndarray):
    return torch.from_numpy(img.transpose(2,0,1)).float() / 255.0

def mask_to_tensor(msk: np.ndarray):
    if msk.max() > 1: msk = (msk > 127).astype(np.uint8)
    return torch.from_numpy(msk[None, ...]).float()

class KvasirSeg(Dataset):
    def __init__(self, root, id_list, img_size=512):
        self.root = Path(root)
        self.imgs = sorted([p for p in (self.root/"images").glob("*") if p.stem in id_list])
        self.masks = {p.stem: p for p in (self.root/"masks").glob("*")}
        self.img_size = img_size
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        ip = self.imgs[idx]; mp = self.masks[ip.stem]
        img = np.array(Image.open(ip).convert("RGB"))
        msk = np.array(Image.open(mp).convert("L"))
        img, msk = resize_image_and_mask(img, msk, self.img_size)
        return to_tensor(img), mask_to_tensor(msk), ip.stem


# ====================== Non-IID via Dirichlet over pseudo-classes ======================
def compute_area_ratio_per_image(root):
    masks = sorted((Path(root)/"masks").glob("*"))
    ratios = {}
    for mp in masks:
        m = np.array(Image.open(mp).convert("L"))
        ratios[mp.stem] = float((m > 127).sum()) / float(m.size)
    return ratios

def bin_by_quantiles(ratio_dict, ids, K=4):
    vals = np.array([ratio_dict[i] for i in ids])
    qs = np.quantile(vals, np.linspace(0,1,K+1))
    for i in range(1, len(qs)):
        if qs[i] <= qs[i-1]: qs[i] = qs[i-1] + 1e-9
    out = {}
    for i in ids:
        v = ratio_dict[i]
        b = np.searchsorted(qs, v, side="right") - 1
        out[i] = int(min(max(b,0), K-1))
    return out, qs.tolist()

def build_non_iid_by_dirichlet(random_state, ids, id2bin, K, n_workers, alpha):
    by_c = [[] for _ in range(K)]
    for i in ids: by_c[id2bin[i]].append(i)
    for c in range(K): random_state.shuffle(by_c[c])
    out = [[] for _ in range(n_workers)]
    for c in range(K):
        pool = by_c[c]
        if not pool: continue
        p = random_state.dirichlet(alpha * np.ones(n_workers))
        sizes = list(random_state.multinomial(len(pool), p))
        off = 0
        for w in range(n_workers):
            take = pool[off:off+sizes[w]]
            out[w].extend(take); off += sizes[w]
    return out

def log_client_stats(ids_per_client, id2bin, K):
    if not is_main(): return
    print("\n[split] per-client counts by pseudo-class (area bins)")
    header = "client " + " ".join([f"bin{c}" for c in range(K)]) + " | total"
    print(header)
    for w, lst in enumerate(ids_per_client):
        cnts = [0]*K
        for i in lst: cnts[id2bin[i]] += 1
        print(f"{w:>6d} " + " ".join([f"{n:>5d}" for n in cnts]) + f" | {sum(cnts):>5d}")


# ====================== Loss & metrics ======================
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        num = 2.0*(p*targets).sum((2,3)) + self.eps
        den = (p.pow(2)+targets.pow(2)).sum((2,3)) + self.eps
        return 1.0 - (num/den).mean()

def bce_dice_loss(logits, targets, pos_weight=None, alpha=0.3):
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    dice = DiceLoss()(logits, targets)
    return alpha*bce + (1.0 - alpha)*dice

@torch.no_grad()
def binary_metrics(logits, targets, thresh=0.4, eps=1e-6):
    p = torch.sigmoid(logits); pred = (p>thresh).float()
    inter = (pred*targets).sum((2,3))
    union = pred.sum((2,3)) + targets.sum((2,3)) - inter
    dice = (2*inter+eps)/(pred.sum((2,3))+targets.sum((2,3))+eps)
    iou  = (inter+eps)/(union+eps)
    return dice.mean().item(), iou.mean().item()


# ====================== BN -> GN (device-safe) ======================
def _choose_groups(C: int, max_groups: int = 32):
    g = min(max_groups, C)
    while g>1 and (C%g)!=0: g-=1
    return g

def replace_bn_with_gn(module: nn.Module, max_groups: int = 32):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            C = child.num_features; G = _choose_groups(C, max_groups)
            ref = getattr(child, "weight", None)
            if ref is not None:
                dev, dtype = ref.device, ref.dtype
            else:
                ref = next(child.parameters(), None) or next(child.buffers())
                dev, dtype = ref.device, ref.dtype
            gn = nn.GroupNorm(G, C, eps=child.eps, affine=child.affine).to(device=dev, dtype=dtype)
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight); gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, max_groups)


# ====================== Flat param helpers ======================
@torch.no_grad()
def get_flat_params(model): return parameters_to_vector([p.data for p in model.parameters()]).detach()

@torch.no_grad()
def set_flat_params(model, flat): vector_to_parameters(flat, [p.data for p in model.parameters()])

def get_flat_grads(model):
    gs=[]
    for p in model.parameters():
        gs.append(torch.zeros_like(p.data) if (p.grad is None) else p.grad)
    return parameters_to_vector(gs)

def synced_steps_per_epoch(local_len, batch_size, device):
    local_steps = math.ceil(local_len / max(1,batch_size))
    t = torch.tensor([local_steps], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())

def make_replacement_loader(dataset, batch_size, steps_per_epoch, epoch, workers=2, seed=1234):
    num_samples = steps_per_epoch * batch_size
    g = torch.Generator().manual_seed(seed + 9973*epoch)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=num_samples, generator=g)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
                      num_workers=workers, pin_memory=True, drop_last=False)


# ====================== Class balance (pos_weight) ======================
def compute_global_pos_weight(ds_dir: Path, train_ids, img_size):
    # rank 0 scans masks to get global positive/negative pixel counts at training resolution
    if dist.get_rank() == 0:
        pos, tot = 0, 0
        for sid in train_ids:
            mp = ds_dir/"masks"/f"{sid}.png"
            if not mp.exists():
                cands = list((ds_dir/"masks").glob(sid + ".*"))
                if not cands: continue
                mp = cands[0]
            m = np.array(Image.open(mp).convert("L"))
            m = cv2.resize(m, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            b = (m > 127).astype(np.uint8)
            pos += int(b.sum())
            tot += int(b.size)
        pw = float((tot - pos) / max(1, pos)) if pos > 0 else 1.0
    else:
        pw = None
    buf = [pw]; dist.broadcast_object_list(buf, src=0)
    return float(buf[0])


# ====================== Eval ======================
@torch.no_grad()
def evaluate(model, loader, device, posw_t, alpha, thr):
    model.eval()
    tot_loss=tot_dice=tot_iou=n=0.0
    for x,y,_ in loader:
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        out = model(x);
        if isinstance(out,(list,tuple)): out=out[0]
        loss = bce_dice_loss(out,y,pos_weight=posw_t,alpha=alpha)
        d,i = binary_metrics(out,y,thresh=thr)
        bs = x.size(0)
        tot_loss += float(loss.item())*bs
        tot_dice += float(d)*bs
        tot_iou  += float(i)*bs
        n += bs
    t = torch.tensor([tot_loss, tot_dice, tot_iou, n], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    tot_loss, tot_dice, tot_iou, n = t.tolist()
    n = max(1.0, n)
    return tot_loss/n, tot_dice/n, tot_iou/n


# ====================== Main (QGM / QG-DSGDm, 4 clients) ======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="./Kvasir_SEG")
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--global_batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save_dir", type=str, default="./runs/qgm_unet34_dirichlet")

    # Non-IID knobs
    ap.add_argument("--noniid_alpha", type=float, default=0.1, help="Dirichlet alpha; smaller = more hetero")
    ap.add_argument("--bins", type=int, default=4, help="pseudo-classes by area quantiles")

    # QGM hyperparams
    ap.add_argument("--lr0", type=float, default=1e-2)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--beta", type=float, default=0.9, help="fast momentum coef for m_t")
    ap.add_argument("--mu", type=float, default=0.9, help="EMA coef for quasi-global buffer mhat")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--gossip_every", type=int, default=1)
    ap.add_argument("--clip_grad", type=float, default=1.0)

    # loss/metrics knobs
    ap.add_argument("--alpha_dice", type=float, default=0.3, help="BCE weight in BCE+Dice")
    ap.add_argument("--thr", type=float, default=0.4, help="threshold for binarizing masks at eval")
    ap.add_argument("--save_preds", type=str, default="")
    args = ap.parse_args()

    rank, world, local_rank, device_id = setup_dist()
    assert world == 4, f"expected world_size=4; got {world}"
    device = torch.device("cuda", device_id)

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    save_dir = Path(args.save_dir);
    if is_main(): save_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Data & splits ----------
    ds_dir = Path(args.data_root); assert_kvasir_structure(ds_dir)
    all_ids = sorted([p.stem for p in (ds_dir/"images").glob("*")])

    if rank == 0:
        rng = np.random.RandomState(args.seed)
        perm = all_ids.copy(); rng.shuffle(perm)
        n=len(perm); n_tr=int(0.8*n); n_val=int(0.1*n)
        train_ids = perm[:n_tr]; val_ids = perm[n_tr:n_tr+n_val]; test_ids = perm[n_tr+n_val:]
    else:
        train_ids = val_ids = test_ids = None
    buf = [train_ids, val_ids, test_ids]; dist.broadcast_object_list(buf, src=0)
    train_ids, val_ids, test_ids = buf

    ratios = compute_area_ratio_per_image(ds_dir)
    id2bin, _ = bin_by_quantiles(ratios, train_ids, K=args.bins)

    if rank == 0:
        rs = np.random.RandomState(args.seed + 11)
        per_client_ids = build_non_iid_by_dirichlet(rs, train_ids, id2bin, args.bins, world, args.noniid_alpha)
    else:
        per_client_ids = None
    buf = [per_client_ids]; dist.broadcast_object_list(buf, src=0)
    per_client_ids = buf[0]
    if is_main(): log_client_stats(per_client_ids, id2bin, args.bins)

    local_train_ids = per_client_ids[rank]
    train_set = KvasirSeg(ds_dir, local_train_ids, img_size=args.img_size)
    val_set   = KvasirSeg(ds_dir, val_ids, img_size=args.img_size)
    test_set  = KvasirSeg(ds_dir, test_ids, img_size=args.img_size)

    per_model_bs = max(1, args.global_batch_size // world)
    steps_per_epoch = synced_steps_per_epoch(len(train_set), per_model_bs, device)

    def make_loader(epoch):
        return make_replacement_loader(train_set, per_model_bs, steps_per_epoch,
                                       epoch=epoch, workers=args.num_workers, seed=args.seed)

    val_sampler  = DistributedSampler(val_set,  num_replicas=world, rank=rank, shuffle=False)
    test_sampler = DistributedSampler(test_set, num_replicas=world, rank=rank, shuffle=False)
    val_loader   = DataLoader(val_set,  batch_size=per_model_bs, sampler=val_sampler,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=per_model_bs, sampler=test_sampler,
                              num_workers=args.num_workers, pin_memory=True)

    # ---------- Model: U-Net (ResNet-34), BN->GN ----------
    model = Unet(backbone_name="resnet34", classes=1, pretrained=False)  # CPU
    replace_bn_with_gn(model, max_groups=32)
    model = model.to(device)

    # *** Ensure identical init across clients ***
    broadcast_parameters_from_rank0(model)

    # ---------- Class balance for BCE ----------
    pos_weight = compute_global_pos_weight(ds_dir, train_ids, args.img_size)
    if is_main(): print(f"[pos_weight] {pos_weight:.2f} (global train set)")
    posw_t = torch.tensor([pos_weight], device=device, dtype=torch.float32)

    # ---------- QGM state ----------
    x_prev = get_flat_params(model).to(device)   # current params snapshot
    mhat   = torch.zeros_like(x_prev, device=device)  # quasi-global momentum buffer
    pair_groups = build_pair_groups(world)

    def lr_at_epoch(e):
        if e < args.warmup_epochs:
            return args.lr0 * float(e+1) / float(max(1,args.warmup_epochs))
        t = (e - args.warmup_epochs) / max(1,(args.epochs - args.warmup_epochs))
        return 0.5 * args.lr0 * (1.0 + math.cos(math.pi * t))

    if is_main():
        print(f"[QGM • Kvasir-SEG • 4 clients] alpha={args.noniid_alpha} bins={args.bins} "
              f"bs_global={args.global_batch_size} bs_per_gpu={per_model_bs} lr0={args.lr0} "
              f"beta={args.beta} mu={args.mu} wd={args.weight_decay} thr={args.thr}")

    best_val = -1.0
    best_path = Path(args.save_dir) / "best_unet34_qgm.pth"
    if is_main():
        with open(Path(args.save_dir)/"log.csv","w") as f:
            f.write("epoch,train_loss,val_loss,val_dice,val_iou,lr\n")

    global_step = 0
    for epoch in range(args.epochs):
        lr = lr_at_epoch(epoch)
        train_loader = make_loader(epoch)
        model.train()
        total_tr_loss = 0.0; n_seen = 0

        it = iter(train_loader)
        for step in range(steps_per_epoch):
            x, y, _ = next(it)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # cache x_t
            x_t = x_prev.clone()

            # grads on x_t
            set_flat_params(model, x_t)
            model.zero_grad(set_to_none=True)
            out = model(x)
            if isinstance(out, (list,tuple)): out = out[0]
            loss = bce_dice_loss(out, y, pos_weight=posw_t, alpha=args.alpha_dice)
            loss.backward()
            if args.clip_grad and args.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

            g_flat = get_flat_grads(model)  # ∇ loss

            # QGM: fast direction and param step
            m_fast = args.beta * mhat + g_flat
            x_half = x_t.mul(1.0 - lr * args.weight_decay).add(m_fast, alpha=-lr)
            set_flat_params(model, x_half)

            # gossip average of parameters
            if ((global_step + 1) % args.gossip_every) == 0:
                round_id = epoch * steps_per_epoch + (step + 1)
                group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
                remote_gossip_avg_params(model, group)

            # update quasi-global buffer
            x_tp1 = get_flat_params(model)
            d_t = (x_t - x_tp1).div(lr)
            mhat.mul_(args.mu).add_(d_t, alpha=(1.0 - args.mu))

            total_tr_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
            x_prev = x_tp1.clone()
            global_step += 1

        # Eval
        val_sampler.set_epoch(epoch+1)
        set_flat_params(model, x_prev)
        vl_loss, vl_dice, vl_iou = evaluate(model, val_loader, device, posw_t, args.alpha_dice, args.thr)

        if is_main():
            tr_loss = total_tr_loss/max(1,n_seen)
            print(f"[epoch {epoch+1:03d}/{args.epochs}] "
                  f"train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} "
                  f"| val_dice={vl_dice:.4f} val_iou={vl_iou:.4f} | lr={lr:.2e}")
            with open(Path(args.save_dir)/"log.csv","a") as f:
                f.write(f"{epoch+1},{tr_loss:.6f},{vl_loss:.6f},{vl_dice:.6f},{vl_iou:.6f},{lr:.6e}\n")
            if vl_dice > best_val:
                best_val = vl_dice
                torch.save({"model": model.state_dict(),
                            "epoch": epoch+1,
                            "val_dice": vl_dice,
                            "val_iou": vl_iou,
                            "args": vars(args)}, best_path)
                print(f"  ↳ saved new best: {best_path} (val_dice={vl_dice:.4f})")

    dist.barrier()

    # Final test
    ckpt = torch.load(best_path, map_location=device)
    set_flat_params(model, x_prev)
    test_sampler.set_epoch(args.epochs+7)
    te_loss, te_dice, te_iou = evaluate(model, test_loader, device, posw_t, args.alpha_dice, args.thr)
    if is_main():
        print(f"[test] loss={te_loss:.4f} dice={te_dice:.4f} iou={te_iou:.4f}")
        with open(Path(args.save_dir)/"test_metrics.json","w") as f:
            json.dump({"loss": te_loss, "dice": te_dice, "iou": te_iou,
                       "best_val_dice": ckpt.get("val_dice", None),
                       "best_val_iou": ckpt.get("val_iou", None)}, f, indent=2)

    # optional predictions
    if args.save_preds:
        out_dir = Path(args.save_preds); out_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        with torch.no_grad():
            for x,_,names in test_loader:
                x=x.to(device,non_blocking=True)
                out=model(x);
                if isinstance(out,(list,tuple)): out=out[0]
                p=torch.sigmoid(out).cpu().numpy()
                for i in range(p.shape[0]):
                    m=(p[i,0]>args.thr).astype(np.uint8)*255
                    Image.fromarray(m).save(out_dir/f"{names[i]}.png")
        if is_main(): print(f"[predictions] saved to {out_dir.resolve()}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
