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

# ----- neighbor groups for ring(process) pairs -----
def build_neighbor_groups(world):
    # groups for every neighbor pair (i, i+1 mod world); reuse for both directions
    groups = {}
    for i in range(world):
        a, b = i, (i + 1) % world
        key = tuple(sorted((a, b)))
        groups[key] = dist.new_group([a, b])
    return groups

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

def build_non_iid_by_dirichlet(rs, ids, id2bin, K, n_clients, alpha):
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

# ====================== Eval======================
@torch.no_grad()
def evaluate_avg_two_clients(model, mu0, mu1, loader, device):
    model.eval()
    s_loss0=s_dice0=s_iou0=s_n0=0.0
    s_loss1=s_dice1=s_iou1=s_n1=0.0
    for x,y,_ in loader:
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        # client 0
        set_flat_params(model, mu0)
        out = model(x);
        if isinstance(out,(tuple,list)): out=out[0]
        loss = bce_dice_loss(out,y)
        d,i = binary_metrics(out,y,thresh=0.5)
        bs = x.size(0)
        s_loss0 += float(loss.item())*bs; s_dice0 += float(d)*bs; s_iou0 += float(i)*bs; s_n0 += bs
        # client 1
        set_flat_params(model, mu1)
        out = model(x);
        if isinstance(out,(tuple,list)): out=out[0]
        loss = bce_dice_loss(out,y)
        d,i = binary_metrics(out,y,thresh=0.5)
        s_loss1 += float(loss.item())*bs; s_dice1 += float(d)*bs; s_iou1 += float(i)*bs; s_n1 += bs

    # average across the two local clients, then reduce across processes
    loss_avg = (s_loss0 + s_loss1) / max(1.0, (s_n0 + s_n1))
    dice_avg = (s_dice0 + s_dice1) / max(1.0, (s_n0 + s_n1))
    iou_avg  = (s_iou0  + s_iou1 ) / max(1.0, (s_n0 + s_n1))
    t = torch.tensor([loss_avg, dice_avg, iou_avg], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= float(dist.get_world_size())
    return float(t[0].item()), float(t[1].item()), float(t[2].item())

# ====================== Gossip helpers ======================
def gid_to_rank_slot(gid):  # 0..7 -> (rank 0..3, slot 0/1)
    return gid // 2, gid % 2

def partner_gid(gid, round_id, n_clients=8):
    # ring pairs: even: (0,1)(2,3)(4,5)(6,7) ; odd: (1,2)(3,4)(5,6)(7,0)
    if (round_id % 2) == 0:  # even
        return gid + 1 if (gid % 2 == 0) else gid - 1
    else:  # odd
        return (gid + 1) % n_clients if (gid % 2 == 1) else (gid - 1 + n_clients) % n_clients

@torch.no_grad()
def local_avg_(a: torch.Tensor, b: torch.Tensor):
    tmp = 0.5 * (a + b)
    a.copy_(tmp); b.copy_(tmp)

@torch.no_grad()
def pair_avg_across_processes_(my_mu: torch.Tensor, other_rank: int, groups_dict, my_rank: int):
    key = tuple(sorted((my_rank, other_rank)))
    grp = groups_dict[key]
    buf = my_mu.contiguous()
    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=grp)
    buf.mul_(0.5)
    my_mu.copy_(buf)

# ====================== Main  ======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="./Kvasir_SEG")
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--global_batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save_dir", type=str, default="./runs/klc_unet34_8clients")

    # Non-IID knobs
    ap.add_argument("--noniid_alpha", type=float, default=0.1)
    ap.add_argument("--bins", type=int, default=4)

    # KLC-Adam hyperparams
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--lr0", type=float, default=5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--clip_grad", type=float, default=1.0)

    # prior/precision proxy
    ap.add_argument("--prior_scale", type=float, default=0.3)
    ap.add_argument("--var_scale", type=float, default=2.0)
    ap.add_argument("--var_eps", type=float, default=1e-8)
    ap.add_argument("--prec_cap", type=float, default=3.0)
    ap.add_argument("--prior_warmup_steps", type=int, default=5000)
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
        per_client_ids = build_non_iid_by_dirichlet(rs, train_ids, id2bin, args.bins, n_clients, args.noniid_alpha)
    else:
        per_client_ids = None
    buf = [per_client_ids]; dist.broadcast_object_list(buf, src=0)
    per_client_ids = buf[0]
    if is_main(): log_client_stats(per_client_ids, id2bin, args.bins)

    # local virtual client ids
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

    # ---------- Per-virtual-client states ----------
    mu0 = get_flat_params(model).to(device)
    mu1 = mu0.clone()

    m0  = torch.zeros_like(mu0, device=device); v0 = torch.zeros_like(mu0, device=device); t0 = 0
    m1  = torch.zeros_like(mu1, device=device); v1 = torch.zeros_like(mu1, device=device); t1 = 0
    global_step0 = 0; global_step1 = 0

    alpha_i = 1.0 / n_clients
    neighbor_groups = build_neighbor_groups(world)  # {(min,max): group}

    def lr_at_epoch(e):
        if e < args.warmup_epochs:
            return args.lr0 * float(e+1) / float(max(1,args.warmup_epochs))
        t = (e - args.warmup_epochs) / max(1,(args.epochs - args.warmup_epochs))
        return args.lr_min + 0.5*(args.lr0 - args.lr_min)*(1.0 + math.cos(math.pi*t))

    def precision_from_vhat(v_hat: torch.Tensor):
        prec = (v_hat + args.var_eps) / args.var_scale
        return torch.clamp(prec, 0.0, args.prec_cap)

    if is_main():
        print(f"[KLC-Adam • 8 clients (2/client per GPU)] "
              f"alpha={args.noniid_alpha} bins={args.bins} "
              f"glob_bs={args.global_batch_size} per_client_bs={per_client_bs} "
              f"lr0={args.lr0} wd={args.weight_decay}")

    best_val = -1.0
    best_path = Path(args.save_dir) / "best_unet34_klc_8clients.pth"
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
            # ====== Consensus step over 8-node ring ======
            round_id = epoch * steps_per_epoch + (step + 1)

            if (round_id % 2) == 0:
                # Even round: local pairs (gid0,gid1) on same process
                local_avg_(mu0, mu1)
            else:
                # Odd round: gid0 pairs with left neighbor process; gid1 with right neighbor
                # Compute partners
                p0 = partner_gid(gid0, round_id, n_clients=8)  # should be gid7 or gid1 depending
                p1 = partner_gid(gid1, round_id, n_clients=8)  # should be gid2 or gid0 depending
                pr0, _ = gid_to_rank_slot(p0)
                pr1, _ = gid_to_rank_slot(p1)
                # Do lower-rank partner first to avoid mismatched ordering
                pairs = [(pr0, 0), (pr1, 1)]  # (partner_rank, slot)
                pairs.sort(key=lambda x: x[0])
                for partner_rank, slot in pairs:
                    if slot == 0:
                        pair_avg_across_processes_(mu0, partner_rank, neighbor_groups, rank)
                    else:
                        pair_avg_across_processes_(mu1, partner_rank, neighbor_groups, rank)

            # ====== Client 0 update ======
            x0, y0, _ = next(it0)
            x0 = x0.to(device, non_blocking=True); y0 = y0.to(device, non_blocking=True)

            # L2 decay on μ0, push to model
            mu0.mul_(1.0 - lr * args.weight_decay)
            set_flat_params(model, mu0)
            model.zero_grad(set_to_none=True)
            out0 = model(x0);
            if isinstance(out0,(tuple,list)): out0 = out0[0]
            loss0 = bce_dice_loss(out0, y0, alpha=0.5)
            loss0.backward()
            if args.clip_grad and args.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

            g0 = - get_flat_grads(model)  # ∇ log-likelihood
            t0 += 1
            b1, b2 = args.beta1, args.beta2
            m0.mul_(b1).add_(g0, alpha=(1.0-b1))
            v0.mul_(b2).addcmul_(g0, g0, value=(1.0-b2))
            m0_hat = m0 / (1.0 - (b1**t0))
            v0_hat = v0 / (1.0 - (b2**t0))
            prec0 = precision_from_vhat(v0_hat)
            ramp0 = min(1.0, float(global_step0+1)/float(args.prior_warmup_steps))
            prior_pull0 = - args.prior_scale * alpha_i * (prec0 * mu0) * ramp0
            gtot0 = m0_hat + prior_pull0
            denom0 = v0_hat.sqrt().add_(args.eps)
            mu0.addcdiv_(gtot0, denom0, value=lr)
            total_tr_loss += float(loss0.item()) * x0.size(0); n_seen += x0.size(0)
            global_step0 += 1

            # ====== Client 1 update ======
            x1, y1, _ = next(it1)
            x1 = x1.to(device, non_blocking=True); y1 = y1.to(device, non_blocking=True)

            mu1.mul_(1.0 - lr * args.weight_decay)
            set_flat_params(model, mu1)
            model.zero_grad(set_to_none=True)
            out1 = model(x1);
            if isinstance(out1,(tuple,list)): out1 = out1[0]
            loss1 = bce_dice_loss(out1, y1, alpha=0.5)
            loss1.backward()
            if args.clip_grad and args.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

            g1 = - get_flat_grads(model)
            t1 += 1
            m1.mul_(b1).add_(g1, alpha=(1.0-b1))
            v1.mul_(b2).addcmul_(g1, g1, value=(1.0-b2))
            m1_hat = m1 / (1.0 - (b1**t1))
            v1_hat = v1 / (1.0 - (b2**t1))
            prec1 = precision_from_vhat(v1_hat)
            ramp1 = min(1.0, float(global_step1+1)/float(args.prior_warmup_steps))
            prior_pull1 = - args.prior_scale * alpha_i * (prec1 * mu1) * ramp1
            gtot1 = m1_hat + prior_pull1
            denom1 = v1_hat.sqrt().add_(args.eps)
            mu1.addcdiv_(gtot1, denom1, value=lr)
            total_tr_loss += float(loss1.item()) * x1.size(0); n_seen += x1.size(0)
            global_step1 += 1

        # ---- Eval (mean over 8 clients) ----
        val_sampler.set_epoch(epoch+1)
        vl_loss, vl_dice, vl_iou = evaluate_avg_two_clients(model, mu0, mu1, val_loader, device)

        if is_main():
            tr_loss = total_tr_loss / max(1, n_seen)
            print(f"[epoch {epoch+1:03d}/{args.epochs}] "
                  f"train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} "
                  f"| val_dice={vl_dice:.4f} val_iou={vl_iou:.4f} | lr={lr:.2e}")
            with open(Path(args.save_dir)/"log.csv","a") as f:
                f.write(f"{epoch+1},{tr_loss:.6f},{vl_loss:.6f},{vl_dice:.6f},{vl_iou:.6f},{lr:.6e}\n")
            if vl_dice > best_val:
                best_val = vl_dice
                torch.save({"mu0": mu0.cpu(), "mu1": mu1.cpu(),
                            "epoch": epoch+1, "val_dice": vl_dice, "val_iou": vl_iou,
                            "args": vars(args)}, best_path)
                print(f"  ↳ saved new best: {best_path} (val_dice={vl_dice:.4f})")

    dist.barrier()

    # ---- Final test (mean over 8 clients) ----
    set_flat_params(model, mu0)  # (model weights don't matter; eval sets each μ)
    test_sampler.set_epoch(args.epochs+7)
    te_loss, te_dice, te_iou = evaluate_avg_two_clients(model, mu0, mu1, test_loader, device)
    if is_main():
        print(f"[test] loss={te_loss:.4f} dice={te_dice:.4f} iou={te_iou:.4f}")
        with open(Path(args.save_dir)/"test_metrics.json","w") as f:
            json.dump({"loss": te_loss, "dice": te_dice, "iou": te_iou,
                       "best_val_dice": best_val}, f, indent=2)

    # optional predictions (from client 0 by default)
    # if you want client-1 preds, set_flat_params(model, mu1) and rerun the loop
    if False:
        pass

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
