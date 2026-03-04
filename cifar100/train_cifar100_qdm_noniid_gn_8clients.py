import os, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset, RandomSampler, DistributedSampler
from torchvision import datasets, transforms
import timm

from torch.nn.utils import parameters_to_vector, vector_to_parameters

# ====== your project utils (same as your gossip script) ======
from utils.data_utils import build_non_iid_by_dirichlet
from utils.setup import setup_dist  # -> (rank, world_size, local_rank, device_id)

# ---------------- Config ----------------
IMG_DIMS = (224, 224)
CLASSES = 100
MODEL_NAME = "resnet50d"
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
                    gn.weight.copy_(child.weight.data)
                    gn.bias.copy_(child.bias.data)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, max_groups)

# ================= Misc helpers =================
def is_main():
    return dist.get_rank() == 0

@torch.no_grad()
def get_flat_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.data for p in model.parameters()])

@torch.no_grad()
def set_flat_params(model: nn.Module, flat: torch.Tensor):
    vector_to_parameters(flat, [p.data for p in model.parameters()])

def get_flat_grads(model: nn.Module) -> torch.Tensor:
    gs = []
    for p in model.parameters():
        gs.append(torch.zeros_like(p.data) if (p.grad is None) else p.grad)
    return parameters_to_vector(gs)

@torch.no_grad()
def broadcast_parameters_from_rank0(model):
    for p in model.parameters():
        dist.broadcast(p.data, src=0)

# ---- gossip groups (pairwise) ----
def build_pair_groups(world):
    assert world % 2 == 0, "pairwise gossip expects even world_size"
    even_pairs = [(i, i+1) for i in range(0, world, 2)]             # (0,1),(2,3),...
    odd_pairs  = [((i+1) % world, (i+2) % world) for i in range(0, world, 2)]  # (1,2),...,(7,0)
    groups = {"even": {}, "odd": {}}
    for a, b in even_pairs:
        g = dist.new_group([a, b])
        groups["even"][a] = g; groups["even"][b] = g
    for a, b in odd_pairs:
        g = dist.new_group([a, b])
        groups["odd"][a]  = g; groups["odd"][b]  = g
    return groups

@torch.no_grad()
def remote_gossip_avg_params(model, group, device_id):
    flat = get_flat_params(model).contiguous()
    torch.cuda.synchronize(device=device_id)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    flat.mul_(0.5)
    set_flat_params(model, flat)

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

# ================= Main (QG-DSGDm) =================
def main():
    rank, world_size, local_rank, device_id = setup_dist()
    torch.backends.cudnn.benchmark = True
    assert world_size == 8, f"This script assumes 8 clients/GPUs; got world_size={world_size}"

    # ----- Hyper-params -----
    EPOCHS = 200
    WARMUP_EPOCHS = 5
    GLOBAL_BS = 256
    per_model_bs = max(1, GLOBAL_BS // world_size)
    workers = max(1, min(4, (os.cpu_count() or 8) // world_size))
    gossip_every = 1
    GAMMA = 0.6  # temperature on precision for consensus


    # QGM hparams
    LR0 = 0.1
    BETA = 0.9   # fast momentum coef (for m_t)
    MU   = 0.9   # EMA for quasi-global buffer \hat{m}_t  (often set MU = BETA)  :contentReference[oaicite:1]{index=1}
    WEIGHT_DECAY = 5e-4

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

    # Non-IID Dirichlet shards (8 clients)
    NONIID_ALPHA = 0.1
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
    buf = [idx_batch]
    dist.broadcast_object_list(buf, src=0)
    idx_batch = buf[0]

    local_idx = idx_batch[rank]
    local_ds  = Subset(full_train, local_idx)

    steps_per_epoch = synced_steps_per_epoch(len(local_ds), per_model_bs, device=device_id)

    # Eval loaders
    train_eval_loader = DataLoader(local_ds, batch_size=per_model_bs,
                                   shuffle=False, num_workers=workers, pin_memory=True)
    test_sampler = DistributedSampler(full_test, num_replicas=world_size, rank=rank, shuffle=False)
    test_loader  = DataLoader(full_test, batch_size=per_model_bs,
                              sampler=test_sampler, num_workers=workers, pin_memory=True)

    # ----- Model: BN->GN, to GPU, broadcast params -----
    if is_main():
        _ = timm.create_model(MODEL_NAME, pretrained=False, num_classes=CLASSES)
    dist.barrier()

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=CLASSES)
    replace_bn_with_gn(model, max_groups=32)
    model = model.to(device_id)
    broadcast_parameters_from_rank0(model)

    crit = nn.CrossEntropyLoss().to(device_id)

    # Pairwise groups
    pair_groups = build_pair_groups(world_size)

    # LR schedule
    def lr_at_epoch(e):
        if e < WARMUP_EPOCHS:
            return LR0 * float(e + 1) / float(max(1, WARMUP_EPOCHS))
        t = (e - WARMUP_EPOCHS) / max(1, (EPOCHS - WARMUP_EPOCHS))
        return 0.5 * LR0 * (1.0 + math.cos(math.pi * t))

    # QG state (all flat)
    x_prev = get_flat_params(model).detach().to(device_id)         # x^{(t)} at loop start
    mhat   = torch.zeros_like(x_prev, device=device_id)            # \hat{m}_0

    start = time.perf_counter()
    global_step = 0
    if is_main():
        print(f"[QGM (QG-DSGDm) • CIFAR-100 • GN • 8 clients] "
              f"bs/gpu={per_model_bs} lr0={LR0:.4f} beta={BETA} mu={MU} wd={WEIGHT_DECAY} epochs={EPOCHS}")

    for epoch in range(EPOCHS):
        model.train()
        lr_val = lr_at_epoch(epoch)

        loader = make_local_loader(local_ds, per_model_bs, workers, epoch, steps_per_epoch,
                                   shard_seed=1234, persistent=False)

        it = iter(loader)
        for step in range(steps_per_epoch):
            images, targets = next(it)
            images = images.to(device_id, non_blocking=True)
            targets = targets.to(device_id, non_blocking=True)

            # --- cache current params as x_t for d_t after mixing ---
            x_t = x_prev.clone()

            # --- gradient on current params ---
            set_flat_params(model, x_t)
            model.zero_grad(set_to_none=True)
            logits = model(images)
            loss = crit(logits, targets)
            loss.backward()

            g_flat = get_flat_grads(model)

            # --- fast direction: m_t = beta * mhat_{t-1} + g_t ---
            m_fast = BETA * mhat + g_flat

            # --- decoupled WD + param step: x_half = (1 - lr*wd)*x_t - lr * m_fast ---
            x_half = x_t.mul(1.0 - lr_val * WEIGHT_DECAY).add(m_fast, alpha=-lr_val)
            set_flat_params(model, x_half)

            # --- gossip mix (pairwise average of params only) ---
            if ((global_step + 1) % gossip_every) == 0:
                round_id = epoch * steps_per_epoch + (step + 1)
                group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
                dist.barrier()  # line up comms CPU-side is fine here
                remote_gossip_avg_params(model, group, device_id)

            # --- grab x_{t+1} after mixing, update quasi-global buffer ---
            x_tp1 = get_flat_params(model)

            # d_t = (x_t - x_{t+1}) / lr   (Algorithm 1 / Eq. (2))
            d_t = (x_t - x_tp1).div(lr_val)

            # \hat{m} <- mu * \hat{m} + (1 - mu) * d_t   (Algorithm 1, line 9)
            mhat.mul_(MU).add_(d_t, alpha=(1.0 - MU))

            # carry forward
            x_prev = x_tp1.clone()
            global_step += 1

        # ---- Periodic eval ----
        if (epoch + 1) % 20 == 0 or (epoch + 1) == EPOCHS:
            test_sampler.set_epoch(epoch + 1)
            set_flat_params(model, x_prev)
            tr_loss, tr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
            te_loss, te_acc = distributed_eval_from_loader(model, test_loader, device_id)
            if is_main():
                print(f"Epoch {epoch + 1:03d}/{EPOCHS} | lr={lr_val:.4e} | "
                      f"train {tr_loss:.4f}/{tr_acc:.2f}%  test {te_loss:.4f}/{te_acc:.2f}%")

    # ----- Final -----
    dist.barrier()
    set_flat_params(model, x_prev)
    test_sampler.set_epoch(EPOCHS)
    ftr_loss, ftr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
    fte_loss, fte_acc = distributed_eval_from_loader(model, test_loader, device_id)
    if is_main():
        print("\n=== Final Results (QGM • CIFAR-100 • GN • non-IID • 8 clients) ===")
        print(f"Train {ftr_loss:.4f}/{ftr_acc:.2f}% | Test {fte_loss:.4f}/{fte_acc:.2f}%")
        print(f"Total time: {(time.perf_counter() - start) / 60:.1f} min")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
