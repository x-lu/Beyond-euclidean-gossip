# gt_sgd_cifar100_gn_8clients_noniid_fix.py
import os, time, math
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
from utils.setup import setup_dist  # -> (rank, world_size, local_rank, device_id)

# ---------------- Config ----------------
IMG_DIMS = (224, 224)
CLASSES  = 100
MODEL    = "resnet50d"
C100_MEAN = [0.5071, 0.4865, 0.4409]
C100_STD  = [0.2673, 0.2564, 0.2762]

# =============== GroupNorm helper (BN -> GN) ===============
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
    # no .data — keep the parameter interface, detach afterwards
    return parameters_to_vector(model.parameters()).detach()

@torch.no_grad()
def set_flat_params(model: nn.Module, flat: torch.Tensor):
    # no .data — write into real Parameter tensors
    vector_to_parameters(flat, model.parameters())

def get_flat_grads(model: nn.Module) -> torch.Tensor:
    # grads may be None early on; map to zeros of the same shape
    gs = []
    for p in model.parameters():
        gs.append(torch.zeros_like(p) if (p.grad is None) else p.grad)
    return parameters_to_vector(gs)

@torch.no_grad()
def broadcast_parameters_from_rank0(model: nn.Module):
    for p in model.parameters():
        dist.broadcast(p, src=0)

# ---- pairwise gossip groups (even/odd alternation) ----
def build_pair_groups(world):
    assert world % 2 == 0, "pairwise gossip expects even world_size"
    even_pairs = [(i, i+1) for i in range(0, world, 2)]                      # (0,1),(2,3),...
    odd_pairs  = [((i+1) % world, (i+2) % world) for i in range(0, world, 2)] # (1,2),(3,4),...,(w-1,0)
    groups = {"even": {}, "odd": {}}
    for a, b in even_pairs:
        g = dist.new_group([a, b])
        groups["even"][a] = g; groups["even"][b] = g
    for a, b in odd_pairs:
        g = dist.new_group([a, b])
        groups["odd"][a]  = g; groups["odd"][b]  = g
    return groups

@torch.no_grad()
def pair_avg_two_(t1: torch.Tensor, t2: torch.Tensor, group):
    dist.all_reduce(t1, op=dist.ReduceOp.SUM, group=group); t1.mul_(0.5)
    dist.all_reduce(t2, op=dist.ReduceOp.SUM, group=group); t2.mul_(0.5)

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

def flat_to_param_views(model, flat_vec: torch.Tensor):
    views, off = [], 0
    for p in model.parameters():
        n = p.numel()
        views.append(flat_vec[off:off+n].view_as(p))
        off += n
    return views

# ================= Main =================
def main():
    rank, world_size, local_rank, device_id = setup_dist()
    torch.backends.cudnn.benchmark = True
    assert world_size == 8, f"expects 8 GPUs; got {world_size}"

    # ----- Hyper-params -----
    EPOCHS          = 200
    WARMUP_EPOCHS   = 5
    GLOBAL_BS       = 256
    per_model_bs    = max(1, GLOBAL_BS // world_size)
    workers         = max(1, min(4, (os.cpu_count() or 8) // world_size))
    WEIGHT_DECAY    = 5e-4
    MIX_EVERY       = 1
    PRE_MIX         = False   # <- try POST-mix first (often more stable on non-IID)

    base_lr_ref     = 0.1
    base_lr         = base_lr_ref * (per_model_bs * world_size / 256.0)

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
    dist.barrier()

    full_train = datasets.CIFAR100(root, train=True,  download=False, transform=tfm)
    full_test  = datasets.CIFAR100(root, train=False, download=False, transform=tfm)

    # Dirichlet non-IID shards (8 clients)
    NONIID_ALPHA = 0.01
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
        assert sum(len(x) for x in idx_batch) == len(full_train)
    else:
        idx_batch = None
    obj = [idx_batch]
    dist.broadcast_object_list(obj, src=0)
    idx_batch = obj[0]

    local_idx = idx_batch[rank]
    local_ds  = Subset(full_train, local_idx)

    steps_per_epoch = synced_steps_per_epoch(len(local_ds), per_model_bs, device=device_id)

    # Eval loaders
    train_eval_loader = DataLoader(local_ds, batch_size=per_model_bs,
                                   shuffle=False, num_workers=workers, pin_memory=True)
    test_sampler = DistributedSampler(full_test, num_replicas=world_size, rank=rank, shuffle=False)
    test_loader  = DataLoader(full_test, batch_size=per_model_bs,
                              sampler=test_sampler, num_workers=workers, pin_memory=True)

    # ----- Model: CPU → BN->GN → CUDA → broadcast -----
    if is_main():
        _ = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
    dist.barrier()

    model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)  # CPU
    replace_bn_with_gn(model, max_groups=32)
    model = model.to(device_id)

    assert all(p.is_cuda for p in model.parameters())
    broadcast_parameters_from_rank0(model)

    criterion = nn.CrossEntropyLoss().to(device_id)

    # ----- GT state -----
    x_flat   = get_flat_params(model).contiguous().to(device_id)
    v_flat   = torch.zeros_like(x_flat)
    g_prev   = torch.zeros_like(x_flat)
    gt_inited = False

    pair_groups = build_pair_groups(world_size)

    def lr_at_epoch(e):
        if e < WARMUP_EPOCHS:
            return base_lr * float(e + 1) / float(max(1, WARMUP_EPOCHS))
        t = (e - WARMUP_EPOCHS) / max(1, (EPOCHS - WARMUP_EPOCHS))
        return 0.5 * base_lr * (1.0 + math.cos(math.pi * t))

    # Debug helpers
    def _cos(a, b, n=4096):
        s = slice(0, min(n, a.numel()))
        an = a[s].norm(); bn = b[s].norm()
        if an.item() == 0.0 or bn.item() == 0.0: return float('nan')
        return float((a[s] @ b[s]) / (an * bn))

    start = time.perf_counter()
    if is_main():
        print(f"[GT-SGD • CIFAR-100 • GN • 8 clients] bs/gpu={per_model_bs} base_lr={base_lr:.4f} "
              f"wd={WEIGHT_DECAY} epochs={EPOCHS} mix_every={MIX_EVERY} pre_mix={PRE_MIX}")

    global_step = 0
    for epoch in range(EPOCHS):
        model.train()
        lr_now = lr_at_epoch(epoch)

        loader = make_local_loader(local_ds, per_model_bs, workers, epoch, steps_per_epoch,
                                   shard_seed=1234, persistent=False)
        it = iter(loader)

        for step in range(steps_per_epoch):
            images, targets = next(it)
            images = images.to(device_id, non_blocking=True)
            targets = targets.to(device_id, non_blocking=True)

            round_id = epoch * steps_per_epoch + (step + 1)

            # (0) optional PRE-mix (x, v)
            if PRE_MIX and ((step + 1) % MIX_EVERY == 0):
                group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
                dist.barrier(device_ids=[device_id])
                pair_avg_two_(x_flat, v_flat, group)

            # (1) write x into model
            set_flat_params(model, x_flat)

            # (2) grad at current iterate
            model.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            g_flat = get_flat_grads(model)

            # (3) tracker update v <- v + (g - g_prev)
            if not gt_inited:
                v_flat.copy_(g_flat)
                g_prev.copy_(g_flat)
                gt_inited = True
            else:
                v_flat.add_(g_flat - g_prev)
                g_prev.copy_(g_flat)

            # (4) in-place param update on the model using v (decoupled WD)
            v_views = flat_to_param_views(model, v_flat)
            with torch.no_grad():
                for p, v in zip(model.parameters(), v_views):
                    if WEIGHT_DECAY > 0.0:
                        p.mul_(1.0 - lr_now * WEIGHT_DECAY)
                    p.add_(v, alpha=-lr_now)

            # (5) mirror model -> x_flat (authoritative)
            with torch.no_grad():
                x_flat.copy_(get_flat_params(model).to(device_id))

            # (6) optional POST-mix (recommended)
            if (not PRE_MIX) and ((step + 1) % MIX_EVERY == 0):
                group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
                dist.barrier(device_ids=[device_id])
                pair_avg_two_(x_flat, v_flat, group)

            # tiny debug for the very first epoch/steps
            if epoch == 0 and step in {0, 1, 2, 10, 50} and is_main():
                with torch.no_grad():
                    gN = g_flat.norm().item(); vN = v_flat.norm().item(); xN = x_flat.norm().item()
                    cos_gv = _cos(g_flat, v_flat)
                    print(f"[DBG e{epoch} s{step}] loss={loss.item():.4f} ||g||={gN:.3e} ||v||={vN:.3e} ||x||={xN:.3e} cos(g,v)={cos_gv:+.3f}",
                          flush=True)

            global_step += 1

        # ---- Periodic eval ----
        if ((epoch + 1) % 20 == 0) or ((epoch + 1) == EPOCHS):
            set_flat_params(model, x_flat)
            test_sampler.set_epoch(epoch + 1)
            tr_loss, tr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
            te_loss, te_acc = distributed_eval_from_loader(model, test_loader, device_id)
            if is_main():
                print(f"Epoch {epoch + 1:03d}/{EPOCHS} | lr={lr_now:.4e} | "
                      f"train {tr_loss:.4f}/{tr_acc:.2f}%  test {te_loss:.4f}/{te_acc:.2f}%")

    # ----- Final report -----
    dist.barrier(device_ids=[device_id])
    set_flat_params(model, x_flat)
    test_sampler.set_epoch(EPOCHS)
    ftr_loss, ftr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
    fte_loss, fte_acc = distributed_eval_from_loader(model, test_loader, device_id)
    if is_main():
        print("\n=== Final Results (GT-SGD • CIFAR-100 • GN • non-IID • 8 clients) ===")
        print(f"Train {ftr_loss:.4f}/{ftr_acc:.2f}% | Test {fte_loss:.4f}/{fte_acc:.2f}%")
        print(f"Total time: {(time.perf_counter() - start) / 60:.1f} min")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
