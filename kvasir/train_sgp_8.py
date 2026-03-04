# train_sgp_8.py
import os, random, argparse, time, math, json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import torch.nn.functional as F

from backboned_unet import Unet

# ====================== Dist utils ======================
def setup_dist(backend="nccl"):
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world = dist.get_world_size()      # physical processes (GPUs)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank, local_rank

def is_main(): return dist.get_rank() == 0

@torch.no_grad()
def broadcast_parameters_from_rank0(model: nn.Module):
    for p in model.parameters():
        dist.broadcast(p, src=0)

# ====================== Dataset ======================
def assert_kvasir_structure(root: Path):
    imgd, mskd = root/"images", root/"masks"
    assert imgd.exists() and mskd.exists(), f"Expected {root}/images and {root}/masks."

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

# ====================== Dirichlet over pseudo-classes ======================
def compute_area_ratio_per_image(root):
    ratios = {}
    for mp in sorted((Path(root)/"masks").glob("*")):
        m = np.array(Image.open(mp).convert("L"))
        ratios[mp.stem] = float((m > 127).sum()) / float(m.size)
    return ratios

def bin_by_quantiles(ratio_dict, ids, K=4):
    vals = np.array([ratio_dict[i] for i in ids])
    qs = np.quantile(vals, np.linspace(0,1,K+1))
    for i in range(1,len(qs)):
        if qs[i] <= qs[i-1]: qs[i] = qs[i-1] + 1e-9
    id2bin = {}
    for i in ids:
        v = ratio_dict[i]
        b = np.searchsorted(qs, v, side="right") - 1
        id2bin[i] = int(min(max(b,0), K-1))
    return id2bin, qs.tolist()

def _base_dirichlet_split(rs, ids, id2bin, K, n_clients, alpha):
    by_c = [[] for _ in range(K)]
    for i in ids: by_c[id2bin[i]].append(i)
    for c in range(K): rs.shuffle(by_c[c])
    out = [[] for _ in range(n_clients)]
    for c in range(K):
        pool = by_c[c]
        if not pool: continue
        p = rs.dirichlet(alpha * np.ones(n_clients))
        sizes = list(rs.multinomial(len(pool), p))
        off = 0
        for w in range(n_clients):
            take = pool[off:off+sizes[w]]
            out[w].extend(take); off += sizes[w]
    return out

def _repair_zero_clients(rs, shards, min_per_client=1):
    n_clients = len(shards)
    changed = False
    while True:
        needers = [w for w,s in enumerate(shards) if len(s) < min_per_client]
        if not needers: break
        donor = max(range(n_clients), key=lambda j: len(shards[j]))
        if len(shards[donor]) <= min_per_client: break
        w = needers[0]
        idx = rs.randint(len(shards[donor]))
        shards[w].append(shards[donor].pop(idx))
        changed = True
    return shards, changed

def build_dirichlet_no_empty(rs, ids, id2bin, K, n_clients, alpha, min_per_client=1, attempts=200):
    last = None
    for _ in range(attempts):
        shards = _base_dirichlet_split(rs, ids, id2bin, K, n_clients, alpha)
        if all(len(s) >= min_per_client for s in shards):
            return shards
        last = shards
    shards, _ = _repair_zero_clients(rs, last, min_per_client=min_per_client)
    return shards

def log_client_stats(ids_per_client, id2bin, K):
    if not is_main(): return
    print("\n[split] per-client counts by area-bin")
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

def bce_dice_loss(logits, targets, alpha=0.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = DiceLoss()(logits, targets)
    return alpha*bce + (1-alpha)*dice

@torch.no_grad()
def binary_metrics(logits, targets, thresh=0.5, eps=1e-6):
    p = torch.sigmoid(logits); pred = (p>thresh).float()
    inter = (pred*targets).sum((2,3))
    union = pred.sum((2,3)) + targets.sum((2,3)) - inter
    dice = (2*inter+eps)/(pred.sum((2,3))+targets.sum((2,3))+eps)
    iou  = (inter+eps)/(union+eps)
    return dice.mean().item(), iou.mean().item()

# ====================== BN -> GN (device-aware) ======================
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
def get_flat_params(model): return parameters_to_vector(model.parameters()).detach()
@torch.no_grad()
def set_flat_params(model, flat): vector_to_parameters(flat, model.parameters())

def get_flat_grads(model):
    gs=[]
    for p in model.parameters():
        gs.append(torch.zeros_like(p) if (p.grad is None) else p.grad)
    return parameters_to_vector(gs)

def synced_steps_per_epoch(len_a, len_b, per_client_bs, device):
    steps_a = math.ceil(len_a / max(1, per_client_bs))
    steps_b = math.ceil(len_b / max(1, per_client_bs))
    local_max = max(steps_a, steps_b)
    t = torch.tensor([local_max], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())

def make_replacement_loader(dataset, batch_size, steps_per_epoch, epoch, workers=2, seed=1234):
    num_samples = steps_per_epoch * batch_size
    g = torch.Generator().manual_seed(seed + 9973*epoch)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=num_samples, generator=g)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
                      num_workers=workers, pin_memory=True, drop_last=False)

# ====================== Eval ======================
@torch.no_grad()
def evaluate_avg_two_clients_sgp(model, x0, w0, x1, w1, loader, device):
    model.eval()
    s_loss0=s_dice0=s_iou0=s_n0=0.0
    s_loss1=s_dice1=s_iou1=s_n1=0.0
    for X,Y,_ in loader:
        X=X.to(device,non_blocking=True); Y=Y.to(device,non_blocking=True)
        # client 0 at debiased params
        z0 = x0 / w0
        set_flat_params(model, z0)
        out = model(X);  out = out[0] if isinstance(out,(tuple,list)) else out
        loss = bce_dice_loss(out,Y)
        d,i = binary_metrics(out,Y)
        bs = X.size(0)
        s_loss0 += float(loss.item())*bs; s_dice0 += float(d)*bs; s_iou0 += float(i)*bs; s_n0 += bs
        # client 1 at debiased params
        z1 = x1 / w1
        set_flat_params(model, z1)
        out = model(X);  out = out[0] if isinstance(out,(tuple,list)) else out
        loss = bce_dice_loss(out,Y)
        d,i = binary_metrics(out,Y)
        s_loss1 += float(loss.item())*bs; s_dice1 += float(d)*bs; s_iou1 += float(i)*bs; s_n1 += bs

    loss_avg = (s_loss0 + s_loss1) / max(1.0, (s_n0 + s_n1))
    dice_avg = (s_dice0 + s_dice1) / max(1.0, (s_n0 + s_n1))
    iou_avg  = (s_iou0  + s_iou1 ) / max(1.0, (s_n0 + s_n1))
    t = torch.tensor([loss_avg, dice_avg, iou_avg], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM); t /= float(dist.get_world_size())
    return float(t[0].item()), float(t[1].item()), float(t[2].item())

# ====================== SGP directed ring  ======================
@torch.no_grad()
def _sgp_mix_one_slot_(x: torch.Tensor, w: torch.Tensor, rank: int, world: int, mix_frac: float):
    if world == 1: return
    left  = (rank - 1 + world) % world
    right = (rank + 1) % world
    # push a fraction to the right neighbor; receive from left
    send_x = (mix_frac * x).contiguous()
    send_w = torch.as_tensor(mix_frac * w, device=w.device, dtype=w.dtype).contiguous()
    recv_x = torch.empty_like(x)
    recv_w = torch.empty_like(send_w)
    ops = [
        dist.P2POp(op=dist.isend, tensor=send_x, peer=right),
        dist.P2POp(op=dist.isend, tensor=send_w, peer=right),
        dist.P2POp(op=dist.irecv, tensor=recv_x, peer=left),
        dist.P2POp(op=dist.irecv, tensor=recv_w, peer=left),
    ]
    reqs = dist.batch_isend_irecv(ops)
    for r in reqs: r.wait()
    x.mul_(1.0 - mix_frac).add_(recv_x)
    w.mul_(1.0 - mix_frac).add_(recv_w)

@torch.no_grad()
def sgp_directed_ring_mix_(x0, w0, x1, w1, rank, world, round_id, mix_frac=0.5):
    # Both virtual clients in this process push along the SAME ring direction each step.
    _sgp_mix_one_slot_(x0, w0, rank, world, mix_frac)
    _sgp_mix_one_slot_(x1, w1, rank, world, mix_frac)

# ====================== Main ======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="./Kvasir_SEG")
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--global_batch_size", type=int, default=16)   # across 8 logical clients
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save_dir", type=str, default="./runs/sgp_unet34_8clients")

    # Non-IID knobs
    ap.add_argument("--noniid_alpha", type=float, default=0.1)
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--min_per_client", type=int, default=1)

    # SGP hyperparams
    ap.add_argument("--base_lr", type=float, default=0.02)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--mix_frac", type=float, default=0.5, help="push fraction to right neighbor")
    args = ap.parse_args()

    rank, world, local_rank, device_id = setup_dist()
    assert world == 4, f"this script expects 4 GPUs (world_size=4); got {world}"
    device = torch.device("cuda", device_id)

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    save_dir = Path(args.save_dir)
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

    n_clients = 8
    if rank == 0:
        rs = np.random.RandomState(args.seed + 11)
        per_client_ids = build_dirichlet_no_empty(
            rs, train_ids, id2bin, args.bins, n_clients, args.noniid_alpha,
            min_per_client=args.min_per_client, attempts=200
        )
        zeros = [w for w,lst in enumerate(per_client_ids) if len(lst)==0]
        if zeros:
            print(f"[warn] repaired empty shards for clients: {zeros}")
    else:
        per_client_ids = None
    buf = [per_client_ids]; dist.broadcast_object_list(buf, src=0)
    per_client_ids = buf[0]
    if is_main(): log_client_stats(per_client_ids, id2bin, args.bins)

    # local virtual client ids for this process
    gid0 = 2*rank
    gid1 = 2*rank + 1
    local_train_ids0 = per_client_ids[gid0]
    local_train_ids1 = per_client_ids[gid1]

    # datasets & loaders per virtual client
    train_set0 = KvasirSeg(ds_dir, local_train_ids0, img_size=args.img_size)
    train_set1 = KvasirSeg(ds_dir, local_train_ids1, img_size=args.img_size)
    val_set    = KvasirSeg(ds_dir, val_ids,            img_size=args.img_size)
    test_set   = KvasirSeg(ds_dir, test_ids,           img_size=args.img_size)

    per_client_bs = max(1, args.global_batch_size // n_clients)
    steps_per_epoch = synced_steps_per_epoch(len(train_set0), len(train_set1), per_client_bs, device)

    def make_loader(ds, epoch):
        return make_replacement_loader(ds, per_client_bs, steps_per_epoch,
                                       epoch=epoch, workers=args.num_workers, seed=args.seed)

    val_sampler  = DistributedSampler(val_set,  num_replicas=world, rank=rank, shuffle=False)
    test_sampler = DistributedSampler(test_set, num_replicas=world, rank=rank, shuffle=False)
    val_loader   = DataLoader(val_set,  batch_size=per_client_bs, sampler=val_sampler,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=per_client_bs, sampler=test_sampler,
                              num_workers=args.num_workers, pin_memory=True)

    # ---------- Model (shared module), BN->GN, identical init ----------
    model = Unet(backbone_name="resnet34", classes=1, pretrained=False)  # CPU
    replace_bn_with_gn(model, max_groups=32)
    model = model.to(device)
    broadcast_parameters_from_rank0(model)  # identical init across processes

    # ---------- SGP states (per virtual client) ----------
    x0 = get_flat_params(model).to(device)   # biased parameters for client 0
    x1 = x0.clone()                          # biased parameters for client 1
    w0 = torch.ones((), device=device)       # push-sum weights (scalars)
    w1 = torch.ones((), device=device)

    def lr_at_epoch(e):
        if e < args.warmup_epochs:
            return args.base_lr * float(e+1) / float(max(1,args.warmup_epochs))
        t = (e - args.warmup_epochs) / max(1,(args.epochs - args.warmup_epochs))
        return 0.5*args.base_lr*(1.0 + math.cos(math.pi*t))

    if is_main():
        print(f"[SGP • 8 clients (2 per GPU)] "
              f"alpha={args.noniid_alpha} bins={args.bins} "
              f"glob_bs={args.global_batch_size} per_client_bs={per_client_bs} "
              f"base_lr={args.base_lr} wd={args.weight_decay} mix_frac={args.mix_frac}")

    best_val = -1.0
    best_path = Path(args.save_dir) / "best_unet34_sgp_8clients.pth"
    if is_main():
        with open(Path(args.save_dir)/"log.csv","w") as f:
            f.write("epoch,train_loss,val_loss,val_dice,val_iou,lr\n")

    for epoch in range(args.epochs):
        lr = lr_at_epoch(epoch)
        it0 = iter(make_loader(train_set0, epoch))
        it1 = iter(make_loader(train_set1, epoch))
        model.train()
        total_tr_loss = 0.0; n_seen = 0

        for step in range(steps_per_epoch):
            round_id = epoch * steps_per_epoch + (step + 1)

            # ====== Directed-ring SGP push-sum mix (x,w) ======
            sgp_directed_ring_mix_(x0, w0, x1, w1, rank, world, round_id, mix_frac=args.mix_frac)

            # ====== Client 0 step at debiased z0 = x0/w0 ======
            X0, Y0, _ = next(it0)
            X0 = X0.to(device, non_blocking=True); Y0 = Y0.to(device, non_blocking=True)
            z0 = x0 / w0
            set_flat_params(model, z0)
            model.zero_grad(set_to_none=True)
            out0 = model(X0); out0 = out0[0] if isinstance(out0,(tuple,list)) else out0
            loss0 = bce_dice_loss(out0, Y0)
            loss0.backward()
            g0 = get_flat_grads(model)
            if args.weight_decay > 0.0:
                x0.mul_(1.0 - lr * args.weight_decay)
            x0.add_(g0, alpha=-lr)
            total_tr_loss += float(loss0.item()) * X0.size(0)
            n_seen += X0.size(0)

            # ====== Client 1 step at debiased z1 = x1/w1 ======
            X1, Y1, _ = next(it1)
            X1 = X1.to(device, non_blocking=True); Y1 = Y1.to(device, non_blocking=True)
            z1 = x1 / w1
            set_flat_params(model, z1)
            model.zero_grad(set_to_none=True)
            out1 = model(X1); out1 = out1[0] if isinstance(out1,(tuple,list)) else out1
            loss1 = bce_dice_loss(out1, Y1)
            loss1.backward()
            g1 = get_flat_grads(model)
            if args.weight_decay > 0.0:
                x1.mul_(1.0 - lr * args.weight_decay)
            x1.add_(g1, alpha=-lr)

        # ---- Eval (mean over 8 clients, each at z=x/w) ----
        val_sampler.set_epoch(epoch+1)
        vl_loss, vl_dice, vl_iou = evaluate_avg_two_clients_sgp(model, x0, w0, x1, w1, val_loader, device)

        if is_main():
            tr_loss = total_tr_loss / max(1, n_seen)
            print(f"[epoch {epoch+1:03d}/{args.epochs}] "
                  f"train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} "
                  f"| val_dice={vl_dice:.4f} val_iou={vl_iou:.4f} | lr={lr:.2e}")
            with open(Path(args.save_dir)/"log.csv","a") as f:
                f.write(f"{epoch+1},{tr_loss:.6f},{vl_loss:.6f},{vl_dice:.6f},{vl_iou:.6f},{lr:.6e}\n")
            if vl_dice > best_val:
                best_val = vl_dice
                torch.save({"x0": x0.cpu(), "x1": x1.cpu(),
                            "w0": w0.cpu(), "w1": w1.cpu(),
                            "epoch": epoch+1, "val_dice": vl_dice, "val_iou": vl_iou,
                            "args": vars(args)}, best_path)
                print(f"  ↳ saved new best: {best_path} (val_dice={vl_dice:.4f})")

    dist.barrier()

    # ---- Final test (mean over 8 clients) ----
    set_flat_params(model, x0 / w0)  # model weights don't matter; eval sets each z
    test_sampler.set_epoch(args.epochs+7)
    te_loss, te_dice, te_iou = evaluate_avg_two_clients_sgp(model, x0, w0, x1, w1, test_loader, device)
    if is_main():
        print(f"[test] loss={te_loss:.4f} dice={te_dice:.4f} iou={te_iou:.4f}")
        with open(Path(args.save_dir)/"test_metrics.json","w") as f:
            json.dump({"loss": te_loss, "dice": te_dice, "iou": te_iou,
                       "best_val_dice": best_val}, f, indent=2)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
