# sgp_cifar100_gn_8clients_noniid_imbalance.py
import os, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset, RandomSampler, DistributedSampler
from torchvision import datasets, transforms
import timm
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# ==== your utils ====
from utils.data_utils import build_non_iid_by_dirichlet
from utils.setup import setup_dist  # must return (rank, world_size, local_rank, device_id)

# ---------------- Config ----------------
IMG_DIMS = (224, 224)   # match ResNet-50 input
CLASSES  = 100
MODEL    = "resnet50d"

# CIFAR-100 mean/std (no augmentation)
C100_MEAN = [0.5071, 0.4865, 0.4409]
C100_STD  = [0.2673, 0.2564, 0.2762]

# ================= GroupNorm helper (BN -> GN) =================
def _choose_groups(C: int, max_groups: int = 32) -> int:
    g = min(max_groups, C)
    while g > 1 and (C % g != 0):
        g -= 1
    return g

def replace_bn_with_gn(module: nn.Module, max_groups: int = 32):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            C = child.num_features
            groups = _choose_groups(C, max_groups=max_groups)
            gn = nn.GroupNorm(num_groups=groups, num_channels=C, eps=child.eps, affine=True)
            with torch.no_grad():
                if child.affine:
                    gn.weight.copy_(child.weight.detach())
                    gn.bias.copy_(child.bias.detach())
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, max_groups)

# ================= Misc helpers =================
def is_main() -> bool:
    return dist.get_rank() == 0

@torch.no_grad()
def get_flat_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach()

@torch.no_grad()
def set_flat_params(model: nn.Module, flat: torch.Tensor):
    vector_to_parameters(flat, model.parameters())

@torch.no_grad()
def broadcast_parameters_from_rank0(model: nn.Module):
    for p in model.parameters():
        dist.broadcast(p, src=0)

# ---- pairing / push-sum groups (pairwise) ----
def matched_partner(rank: int, world: int, round_id: int):
    """Alternating pairing: even rounds (0,1),(2,3),...; odd rounds (1,2),...,(w-1,0)."""
    if world == 1: return None
    if world % 2 == 0:
        if round_id % 2 == 0:
            return rank + 1 if (rank % 2 == 0) else rank - 1
        else:
            return (rank + 1) % world if (rank % 2 == 1) else (rank - 1) % world
    else:
        # not used here (world=8), but kept for completeness
        skip = round_id % world
        if rank == skip: return None
        r = rank - 1 if rank > skip else rank
        rp = r + 1 if (r % 2 == 0) else r - 1
        partner = rp + 1 if rp >= skip else rp
        return partner % world

def build_p2p_groups(world: int):
    """Build a 2-party group for every unordered pair (a,b)."""
    per_rank = {r: {} for r in range(world)}
    for a in range(world):
        for b in range(a + 1, world):
            g = dist.new_group([a, b])
            per_rank[a][b] = g
            per_rank[b][a] = g
    return per_rank

@torch.no_grad()
def pushsum_p2p(x: torch.Tensor, w: torch.Tensor, round_id: int, rank: int, world: int, p2p_groups):
    """
    Pairwise push-sum step (size-2 group). We average both x and w (sum then *0.5).
    With z=x/w, this computes pooled ratio (x_i+x_j)/(w_i+w_j) after the step.
    """
    partner = matched_partner(rank, world, round_id)
    if partner is None: return x, w
    g = p2p_groups[rank][partner]
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=g); x.mul_(0.5)
    dist.all_reduce(w, op=dist.ReduceOp.SUM, group=g); w.mul_(0.5)
    return x, w

# ---- data helpers ----
def make_local_loader(local_ds, batch_size, workers, epoch, steps_per_epoch,
                      shard_seed=1234, persistent=False):
    num_samples = steps_per_epoch * batch_size
    gen = torch.Generator().manual_seed(shard_seed + 9973 * epoch)
    sampler = RandomSampler(local_ds, replacement=True, num_samples=num_samples, generator=gen)
    return DataLoader(
        local_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=persistent,
        drop_last=False,
        prefetch_factor=2 if workers > 0 else None,
    )

def synced_steps_per_epoch(local_len, batch_size, device):
    local_steps = math.ceil(local_len / max(1, batch_size))
    t = torch.tensor([local_steps], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())

# ---- eval ----
@torch.no_grad()
def distributed_eval_from_loader(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss().to(device)
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        out = model(images)
        loss_sum += crit(out, labels).item() * labels.size(0)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += labels.size(0)
    loss_t = torch.tensor([loss_sum], device=device, dtype=torch.float64)
    corr_t = torch.tensor([correct],  device=device, dtype=torch.float64)
    totl_t = torch.tensor([total],    device=device, dtype=torch.float64)
    dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
    dist.all_reduce(corr_t, op=dist.ReduceOp.SUM)
    dist.all_reduce(totl_t, op=dist.ReduceOp.SUM)
    return (loss_t.item()/max(1.0, totl_t.item()),
            100.0 * corr_t.item()/max(1.0, totl_t.item()))

# ----- Imbalance controls (one client is small) -----
def apply_size_imbalance(idx_batches, delta: float, victim: int, redistribute: bool, rs: np.random.RandomState):
    """
    Make client `victim` smaller: keep about delta * (N/world) samples for it.
    Overflow samples optionally redistributed to other clients to preserve total size.
    """
    assert 0.0 < delta <= 1.0, "delta must be in (0,1]"
    W = len(idx_batches)
    N = sum(len(b) for b in idx_batches)
    mean_n = N // W

    idx_batches = [list(b) for b in idx_batches]
    victim = int(victim) % W

    cur = np.array(idx_batches[victim], dtype=np.int64)
    rs.shuffle(cur)

    target_small = max(1, min(len(cur), int(round(delta * mean_n))))
    small = cur[:target_small].tolist()
    overflow = cur[target_small:].tolist()

    idx_batches[victim] = small

    if redistribute and len(overflow) > 0:
        others = [i for i in range(W) if i != victim]
        rs.shuffle(overflow)
        for j, idx in enumerate(overflow):
            dst = others[j % len(others)]
            idx_batches[dst].append(int(idx))

    return idx_batches

# ================= Main =================
def main():
    # ---- argparse ----
    ap = argparse.ArgumentParser(description="SGP on CIFAR-100 (GN) with non-IID and size imbalance")
    ap.add_argument("--delta",  type=float, default=0.25, help="Small client's relative size vs avg per-client (0<delta<=1)")
    ap.add_argument("--victim", type=int,   default=0,     help="Rank id of the small client")
    ap.add_argument("--no-redist", action="store_true",    help="Do not redistribute removed samples to other clients")
    ap.add_argument("--weighted-init", action="store_true",help="Initialize push-sum w_i=|D_i| (weighted average consensus)")
    args = ap.parse_args()

    rank, world_size, local_rank, device_id = setup_dist()
    torch.backends.cudnn.benchmark = True
    assert world_size == 8, f"This script assumes 8 clients/GPUs; got world_size={world_size}"

    # ----- Hyper-params -----
    EPOCHS          = 200
    GLOBAL_BS       = 256                   # global across 8 clients
    per_model_bs    = max(1, GLOBAL_BS // world_size)
    workers         = max(1, min(4, (os.cpu_count() or 8) // world_size))

    LR0, MOM, WD    = 0.2, 0.9, 5e-4
    WARMUP_STEPS    = 500                  # local-only SGP warmup steps
    PUSH_EVERY      = 20                   # mix every K steps after warmup

    # ----- Data -----
    tfm = transforms.Compose([
        transforms.Resize(IMG_DIMS),
        transforms.ToTensor(),
        transforms.Normalize(C100_MEAN, C100_STD),
    ])
    root = "./data"
    if is_main():
        _ = datasets.CIFAR100(root, train=True,  download=True, transform=tfm)
        _ = datasets.CIFAR100(root, train=False, download=True, transform=tfm)
    dist.barrier()  # CPU-side barrier

    full_train = datasets.CIFAR100(root, train=True,  download=False, transform=tfm)
    full_test  = datasets.CIFAR100(root, train=False, download=False, transform=tfm)

    # Build 8 Dirichlet shards + size imbalance
    NONIID_ALPHA = 1.0
    indices2targets = list(zip(range(len(full_train)), full_train.targets))
    seed = 1234
    if rank == 0:
        rs = np.random.RandomState(seed)
        idx_batch = build_non_iid_by_dirichlet(
            random_state=rs,
            indices2targets=indices2targets,
            non_iid_alpha=NONIID_ALPHA,
            num_classes=CLASSES,
            num_indices=len(full_train),
            n_workers=world_size,
        )
        # Apply size imbalance
        if args.delta < 0.999:
            idx_batch = apply_size_imbalance(
                idx_batches=idx_batch,
                delta=float(args.delta),
                victim=int(args.victim),
                redistribute=(not args.no_redist),
                rs=rs
            )
        sizes = [len(x) for x in idx_batch]
        print(f"[Shard sizes] victim={args.victim} delta={args.delta} redist={not args.no_redist} -> {sizes} (sum={sum(sizes)})")
        assert sum(len(x) for x in idx_batch) == len(full_train)
    else:
        idx_batch = None

    obj = [idx_batch]
    dist.broadcast_object_list(obj, src=0)
    idx_batch = obj[0]

    # Local dataset per rank
    local_idx = idx_batch[rank]
    local_ds  = Subset(full_train, local_idx)
    local_samples = len(local_idx)

    # Steps per epoch (sync max across nodes)
    steps_per_epoch = synced_steps_per_epoch(len(local_ds), per_model_bs, device=device_id)

    # Eval loaders
    train_eval_loader = DataLoader(local_ds, batch_size=per_model_bs,
                                   shuffle=False, num_workers=workers, pin_memory=True)
    test_sampler = DistributedSampler(full_test, num_replicas=world_size, rank=rank, shuffle=False)
    test_loader  = DataLoader(full_test, batch_size=per_model_bs,
                              sampler=test_sampler, num_workers=workers, pin_memory=True)

    # ----- Model: build on CPU → BN->GN → CUDA → broadcast -----
    if is_main():
        _ = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
    dist.barrier()  # keep CPU-side

    model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)  # CPU
    replace_bn_with_gn(model, max_groups=32)                                 # GN everywhere
    model = model.to(device_id)                                              # CUDA
    assert all(p.is_cuda for p in model.parameters())
    broadcast_parameters_from_rank0(model)

    criterion = nn.CrossEntropyLoss().to(device_id)
    optimizer = optim.SGD(model.parameters(), lr=LR0, momentum=MOM, weight_decay=WD)

    # SGP state (push-sum)
    z = get_flat_params(model).contiguous().to(device_id, dtype=torch.float32)  # debiased params (vector)
    if args.weighted_init:
        w = torch.tensor([float(local_samples)], device=device_id, dtype=torch.float32)  # weight = shard size
    else:
        w = torch.ones(1, device=device_id, dtype=torch.float32)
    x = z * w  # numerator

    # build all 2-party groups once
    p2p_groups = build_p2p_groups(world_size)
    try:
        dist.barrier(device_ids=[device_id])
    except TypeError:
        dist.barrier()

    def lr_at_epoch(e):
        return 0.5 * LR0 * (1.0 + math.cos(math.pi * e / EPOCHS))

    start = time.perf_counter()
    global_step = 0
    if is_main():
        print(f"[SGP • CIFAR-100 • GN • 8 clients] bs/gpu={per_model_bs} "
              f"lr0={LR0} mom={MOM} wd={WD} push_every={PUSH_EVERY} warmup_steps={WARMUP_STEPS} "
              f"victim={args.victim} delta={args.delta} redist={not args.no_redist} "
              f"weighted_init={args.weighted_init}")

    for epoch in range(EPOCHS):
        model.train()
        lr_now = lr_at_epoch(epoch)
        for pg in optimizer.param_groups: pg["lr"] = lr_now

        # replacement sampling (equalize #steps across clients)
        loader = make_local_loader(local_ds, per_model_bs, workers, epoch, steps_per_epoch,
                                   shard_seed=1234, persistent=False)
        it = iter(loader)

        for step in range(steps_per_epoch):
            # write debiased z into model
            set_flat_params(model, z)

            images, targets = next(it)
            images = images.to(device_id, non_blocking=True)
            targets = targets.to(device_id, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()  # updates model params (which currently hold z)

            # refresh params → numerator x := z * w
            z = get_flat_params(model)    # updated model params
            x.copy_(z).mul_(w)            # numerator for push-sum

            # pairwise push-sum after warmup at fixed cadence
            do_push = (global_step >= WARMUP_STEPS) and (((global_step + 1) % PUSH_EVERY) == 0)
            if do_push:
                round_id = epoch * steps_per_epoch + (step + 1)
                try:
                    dist.barrier(device_ids=[device_id])  # align comms
                except TypeError:
                    dist.barrier()
                x, w = pushsum_p2p(x, w, round_id, rank, world_size, p2p_groups)

            # debias and write back for next step
            z = x / w
            set_flat_params(model, z)

            global_step += 1

        # ---- Periodic eval ----
        if ((epoch + 1) % 20 == 0) or ((epoch + 1) == EPOCHS):
            test_sampler.set_epoch(epoch + 1)
            tr_loss, tr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
            te_loss, te_acc = distributed_eval_from_loader(model, test_loader, device_id)
            if is_main():
                print(f"Epoch {epoch + 1:03d}/{EPOCHS} | lr={lr_now:.4e} | "
                      f"train {tr_loss:.4f}/{tr_acc:.2f}%  test {te_loss:.4f}/{te_acc:.2f}%")

    # ----- Final report -----
    try:
        dist.barrier(device_ids=[device_id])
    except TypeError:
        dist.barrier()
    test_sampler.set_epoch(EPOCHS)
    ftr_loss, ftr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
    fte_loss, fte_acc = distributed_eval_from_loader(model, test_loader, device_id)
    if is_main():
        print("\n=== Final Results (SGP • CIFAR-100 • GN • non-IID+imbalance • 8 clients) ===")
        print(f"Train {ftr_loss:.4f}/{ftr_acc:.2f}% | Test {fte_loss:.4f}/{fte_acc:.2f}%")
        print(f"Total time: {(time.perf_counter() - start) / 60:.1f} min")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
