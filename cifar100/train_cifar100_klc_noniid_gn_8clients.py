# import os, time, math
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.distributed as dist
# from torch.utils.data import DataLoader, Subset, RandomSampler, DistributedSampler
# from torchvision import datasets, transforms
# import timm
# from torch.nn.utils import parameters_to_vector, vector_to_parameters
#
# # ====== project utils ======
# from utils.data_utils import build_non_iid_by_dirichlet
# from utils.setup import setup_dist  # -> (rank, world_size, local_rank, device_id)
#
# # ---------------- Config ----------------
# IMG_DIMS = (224, 224)
# CLASSES  = 100
# MODEL    = "resnet50d"
# C100_MEAN = [0.5071, 0.4865, 0.4409]
# C100_STD  = [0.2673, 0.2564, 0.2762]
#
# # =============== GroupNorm helper (BN -> GN) ===============
# def _choose_groups(C: int, max_groups: int = 32) -> int:
#     g = min(max_groups, C)
#     while g > 1 and (C % g != 0): g -= 1
#     return g
#
# def replace_bn_with_gn(module: nn.Module, max_groups: int = 32):
#     for name, child in list(module.named_children()):
#         if isinstance(child, nn.BatchNorm2d):
#             C = child.num_features
#             groups = _choose_groups(C, max_groups=max_groups)
#             gn = nn.GroupNorm(num_groups=groups, num_channels=C, eps=child.eps, affine=True)
#             with torch.no_grad():
#                 if child.affine:
#                     gn.weight.copy_(child.weight.detach())
#                     gn.bias.copy_(child.bias.detach())
#             setattr(module, name, gn)
#         else:
#             replace_bn_with_gn(child, max_groups)
#
# # ================= Misc helpers =================
# def is_main(): return dist.get_rank() == 0
#
# @torch.no_grad()
# def get_flat_params(model: nn.Module) -> torch.Tensor:
#     return parameters_to_vector(model.parameters()).detach()
#
# @torch.no_grad()
# def set_flat_params(model: nn.Module, flat: torch.Tensor):
#     vector_to_parameters(flat, model.parameters())
#
# def get_flat_grads(model: nn.Module) -> torch.Tensor:
#     gs = []
#     for p in model.parameters():
#         gs.append(torch.zeros_like(p) if (p.grad is None) else p.grad)
#     return parameters_to_vector(gs)
#
# def flat_to_param_views(model, flat: torch.Tensor):
#     views, off = [], 0
#     for p in model.parameters():
#         n = p.numel()
#         views.append(flat[off:off+n].view_as(p))
#         off += n
#     return views
#
# @torch.no_grad()
# def broadcast_parameters_from_rank0(model):
#     for p in model.parameters():
#         dist.broadcast(p, src=0)
#
# # ---- pairwise gossip groups (even/odd alternation) ----
# def build_pair_groups(world):
#     assert world % 2 == 0, "pairwise gossip expects even world_size"
#     even_pairs = [(i, i+1) for i in range(0, world, 2)]
#     odd_pairs  = [((i+1) % world, (i+2) % world) for i in range(0, world, 2)]
#     groups = {"even": {}, "odd": {}}
#     for a, b in even_pairs:
#         g = dist.new_group([a, b]); groups["even"][a] = g; groups["even"][b] = g
#     for a, b in odd_pairs:
#         g = dist.new_group([a, b]); groups["odd"][a]  = g; groups["odd"][b]  = g
#     return groups
#
# # ---- data helpers ----
# def make_local_loader(local_ds, batch_size, workers, epoch, steps_per_epoch,
#                       shard_seed=1234, persistent=False):
#     num_samples = steps_per_epoch * batch_size
#     gen = torch.Generator().manual_seed(shard_seed + 9973 * epoch)
#     sampler = RandomSampler(local_ds, replacement=True, num_samples=num_samples, generator=gen)
#     return DataLoader(local_ds, batch_size=batch_size, sampler=sampler, shuffle=False,
#                       num_workers=workers, pin_memory=True, persistent_workers=persistent,
#                       drop_last=False, prefetch_factor=2 if workers > 0 else None)
#
# def synced_steps_per_epoch(local_len, batch_size, device):
#     local_steps = math.ceil(local_len / max(1, batch_size))
#     t = torch.tensor([local_steps], device=device, dtype=torch.int32)
#     dist.all_reduce(t, op=dist.ReduceOp.MAX)
#     return int(t.item())
#
# # ---- eval ----
# @torch.no_grad()
# def distributed_eval_from_loader(model, loader, device):
#     model.eval()
#     crit = nn.CrossEntropyLoss().to(device)
#     loss_sum, correct, total = 0.0, 0, 0
#     for images, labels in loader:
#         images = images.to(device, non_blocking=True)
#         labels = labels.to(device, non_blocking=True)
#         out = model(images)
#         loss_sum += crit(out, labels).item() * labels.size(0)
#         correct  += (out.argmax(1) == labels).sum().item()
#         total    += labels.size(0)
#     loss_t = torch.tensor([loss_sum], device=device, dtype=torch.float64)
#     corr_t = torch.tensor([correct],  device=device, dtype=torch.float64)
#     totl_t = torch.tensor([total],    device=device, dtype=torch.float64)
#     dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
#     dist.all_reduce(corr_t, op=dist.ReduceOp.SUM)
#     dist.all_reduce(totl_t, op=dist.ReduceOp.SUM)
#     return (loss_t.item()/max(1.0, totl_t.item()),
#             100.0 * corr_t.item()/max(1.0, totl_t.item()))
#
# # ================= Main  =================
# def main():
#     rank, world_size, local_rank, device_id = setup_dist()
#     torch.backends.cudnn.benchmark = True
#     assert world_size == 8, f"expects 8 GPUs; got {world_size}"
#
#     # ----- Hyper-params -----
#     EPOCHS = 200
#     WARMUP_EPOCHS = 5
#     GLOBAL_BS = 256
#     per_model_bs = max(1, GLOBAL_BS // world_size)
#     workers = max(1, min(4, (os.cpu_count() or 8) // world_size))
#
#     # Adam hyper-params and step-size ρ_t
#     B1, B2, EPS = 0.9, 0.99, 1e-8          # STEP 4: use β2=0.99 (faster)
#     LR0, LR_MIN = 0.04, 0.01         # cosine floor (no aug)
#     DENOM_MIN = 1e-3                       # STEP 4: clamp denominator
#
#     # Prior & split weights
#     alpha_i = 1.0 / world_size
#     PRIOR_PREC = 1e-3
#     L2_DECAY = 1e-3
#
#     # Adam-variance → precision proxy controls
#     PRIOR_SCALE = 0.15
#     VAR_SCALE, VAR_EPS = 2.0, 1e-8
#     PREC_CAP = 3.0
#     PRIOR_WARMUP_STEPS = 8000              # a bit longer warmup (no aug)
#     CLIP_NORM = 1.0
#
#     # STEP 3: λ-consensus controls
#     GOSSIP_EVERY = 1
#     GAMMA = 0.6                             # temperature on precision for consensus
#
#     # ----- Data -----
#     tfm = transforms.Compose([
#         transforms.Resize(IMG_DIMS),
#         transforms.ToTensor(),
#         transforms.Normalize(C100_MEAN, C100_STD),
#     ])
#     root = "./data"
#     if is_main():
#         _ = datasets.CIFAR100(root, train=True,  download=True, transform=tfm)
#         _ = datasets.CIFAR100(root, train=False, download=True, transform=tfm)
#     dist.barrier()
#
#     full_train = datasets.CIFAR100(root, train=True,  download=False, transform=tfm)
#     full_test  = datasets.CIFAR100(root, train=False, download=False, transform=tfm)
#
#     # Non-IID Dirichlet shards (8 clients)
#     NONIID_ALPHA = 1.0
#     indices2targets = list(zip(range(len(full_train)), full_train.targets))
#     seed = 1234
#     if rank == 0:
#         rs = np.random.RandomState(seed)
#         idx_batch = build_non_iid_by_dirichlet(
#             random_state=rs,
#             indices2targets=indices2targets,
#             non_iid_alpha=NONIID_ALPHA,
#             num_classes=CLASSES,
#             num_indices=len(full_train),
#             n_workers=world_size,
#         )
#         assert sum(len(x) for x in idx_batch) == len(full_train)
#     else:
#         idx_batch = None
#     buf = [idx_batch]
#     dist.broadcast_object_list(buf, src=0)
#     idx_batch = buf[0]
#
#     local_idx = idx_batch[rank]
#     local_ds  = Subset(full_train, local_idx)
#
#     steps_per_epoch = synced_steps_per_epoch(len(local_ds), per_model_bs, device=device_id)
#
#     # Eval loaders
#     train_eval_loader = DataLoader(local_ds, batch_size=per_model_bs,
#                                    shuffle=False, num_workers=workers, pin_memory=True)
#     test_sampler = DistributedSampler(full_test, num_replicas=world_size, rank=rank, shuffle=False)
#     test_loader  = DataLoader(full_test, batch_size=per_model_bs,
#                               sampler=test_sampler, num_workers=workers, pin_memory=True)
#
#     # ----- Model: BN->GN, to GPU, broadcast params -----
#     if is_main():
#         _ = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
#     dist.barrier()
#
#     model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)  # CPU
#     replace_bn_with_gn(model, max_groups=32)
#     model = model.to(device_id)
#     broadcast_parameters_from_rank0(model)
#
#     crit = nn.CrossEntropyLoss().to(device_id)
#     pair_groups = build_pair_groups(world_size)
#
#     # LR schedule ρ_t
#     def lr_at_epoch(e):
#         if e < WARMUP_EPOCHS:
#             return LR0 * float(e + 1) / float(max(1, WARMUP_EPOCHS))
#         t = (e - WARMUP_EPOCHS) / max(1, (EPOCHS - WARMUP_EPOCHS))
#         return LR_MIN + 0.5*(LR0 - LR_MIN)*(1.0 + math.cos(math.pi * t))
#
#     # ----- KLC–Adam state -----
#     mu = get_flat_params(model).to(device_id)           # μ_0
#     m  = torch.zeros_like(mu, device=device_id)         # m_0
#     v  = torch.zeros_like(mu, device=device_id)         # v_0
#     # === STEP 4: AMSGrad state ===
#     v_max = torch.zeros_like(mu, device=device_id)      # keeps max of v_hat
#     # === STEP 3: λ-consensus precision memory ===
#     prec_prev = torch.full_like(mu, 0.1, device=device_id)  # safe small precision
#
#     t_adam = 0
#     global_step = 0
#
#     def precision_from_vhat(v_hat: torch.Tensor) -> torch.Tensor:
#         prec = (v_hat + VAR_EPS) / VAR_SCALE
#         return torch.clamp(prec, 0.0, PREC_CAP)
#
#     start = time.perf_counter()
#     if is_main():
#         print(f"[KLC–Adam (λ-consensus+AMSGrad) • CIFAR-100 • GN • 8 clients] "
#               f"bs/gpu={per_model_bs} lr0={LR0:.4f} beta1={B1} beta2={B2} prior_prec={PRIOR_PREC}")
#
#     for epoch in range(EPOCHS):
#         lr_val = lr_at_epoch(epoch)
#
#         loader = make_local_loader(local_ds, per_model_bs, workers, epoch, steps_per_epoch,
#                                    shard_seed=1234, persistent=False)
#         it = iter(loader)
#
#         for step in range(steps_per_epoch):
#             images, targets = next(it)
#             images = images.to(device_id, non_blocking=True)
#             targets = targets.to(device_id, non_blocking=True)
#
#             # ---------- STEP 3: λ-consensus (KL-barycentric with temperature γ) ----------
#             if ((global_step + 1) % GOSSIP_EVERY) == 0:
#                 round_id = epoch * steps_per_epoch + (step + 1)
#                 group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
#                 dist.barrier(device_ids=[device_id])
#
#                 # temperatured precision from previous second moment
#                 prec_t = torch.clamp(prec_prev, 0.0, PREC_CAP).pow(GAMMA)
#                 lam1 = prec_t * mu     # λ1 = Λ μ
#                 lam2 = prec_t          # λ2 = Λ
#
#                 tmp1, tmp2 = lam1.clone(), lam2.clone()
#                 dist.all_reduce(tmp1, op=dist.ReduceOp.SUM, group=group); tmp1.mul_(0.5)
#                 dist.all_reduce(tmp2, op=dist.ReduceOp.SUM, group=group); tmp2.mul_(0.5)
#
#                 # recover μ from λ-space average
#                 mu.copy_(tmp1 / (tmp2 + 1e-8))
#
#             # ---------- Local log-likelihood gradient (decoupled L2 on μ) ----------
#             mu.mul_(1.0 - lr_val*L2_DECAY)
#             set_flat_params(model, mu)
#             model.zero_grad(set_to_none=True)
#             logits = model(images)
#             loss = crit(logits, targets)
#             loss.backward()
#
#             torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
#
#             grad_loss = get_flat_grads(model)  # ∇ loss
#             g_like = -grad_loss                # ∇ log p(X|θ) = -∇ loss
#
#             # ---------- STEP 4: Adam moments + AMSGrad + denom clamp ----------
#             t_adam += 1
#             m.mul_(B1).add_(g_like, alpha=(1.0 - B1))
#             v.mul_(B2).addcmul_(g_like, g_like, value=(1.0 - B2))
#
#             m_hat = m / (1.0 - (B1 ** t_adam))
#             v_hat = v / (1.0 - (B2 ** t_adam))
#
#             # AMSGrad & safe denom
#             v_max = torch.maximum(v_max, v_hat)
#             denom = v_max.sqrt().add_(EPS)
#             denom.clamp_(min=DENOM_MIN)
#
#             # precision proxy for prior (for this step) and cache for next λ-consensus
#             prec_now = precision_from_vhat(v_hat)
#             prec_prev = prec_now.detach()
#
#             # prior pull (size-agnostic here; α_i is uniform)
#             ramp = min(1.0, float(global_step + 1) / float(PRIOR_WARMUP_STEPS))
#             prior_pull = - PRIOR_SCALE * alpha_i * (prec_now * mu) * ramp
#
#             # total direction in mean space
#             g = m_hat + prior_pull
#             mu.addcdiv_(g, denom, value=lr_val)  # ascend ELBO approx
#
#             global_step += 1
#
#         # ---- Eval ----
#         if (epoch + 1) % 20 == 0 or (epoch + 1) == EPOCHS:
#             set_flat_params(model, mu)
#             test_sampler.set_epoch(epoch + 1)
#             tr_loss, tr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
#             te_loss, te_acc = distributed_eval_from_loader(model, test_loader, device_id)
#             if is_main():
#                 print(f"Epoch {epoch + 1:03d}/{EPOCHS} | lr={lr_val:.4e} | "
#                       f"train {tr_loss:.4f}/{tr_acc:.2f}%  test {te_loss:.4f}/{te_acc:.2f}%")
#
#     # ----- Final -----
#     dist.barrier(device_ids=[device_id])
#     set_flat_params(model, mu)
#     test_sampler.set_epoch(EPOCHS)
#     ftr_loss, ftr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
#     fte_loss, fte_acc = distributed_eval_from_loader(model, test_loader, device_id)
#     if is_main():
#         print("\n=== Final Results (KLC–Adam • λ-consensus + AMSGrad • CIFAR-100 • GN • non-IID • 8 clients) ===")
#         print(f"Train {ftr_loss:.4f}/{ftr_acc:.2f}% | Test {fte_loss:.4f}/{fte_acc:.2f}%")
#         print(f"Total time: {(time.perf_counter() - start) / 60:.1f} min")
#
#     dist.destroy_process_group()
#
# if __name__ == "__main__":
#     main()


import os, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset, RandomSampler, DistributedSampler
from torchvision import datasets, transforms
import timm
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# ====== project utils ======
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
    while g > 1 and (C % g != 0): g -= 1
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
def is_main(): return dist.get_rank() == 0

@torch.no_grad()
def get_flat_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach()

@torch.no_grad()
def set_flat_params(model: nn.Module, flat: torch.Tensor):
    vector_to_parameters(flat, model.parameters())

def get_flat_grads(model: nn.Module) -> torch.Tensor:
    gs = []
    for p in model.parameters():
        gs.append(torch.zeros_like(p) if (p.grad is None) else p.grad)
    return parameters_to_vector(gs)

def flat_to_param_views(model, flat: torch.Tensor):
    views, off = [], 0
    for p in model.parameters():
        n = p.numel()
        views.append(flat[off:off+n].view_as(p))
        off += n
    return views

@torch.no_grad()
def broadcast_parameters_from_rank0(model):
    for p in model.parameters():
        dist.broadcast(p, src=0)

# ---- pairwise gossip groups (even/odd alternation) ----
def build_pair_groups(world):
    assert world % 2 == 0, "pairwise gossip expects even world_size"
    even_pairs = [(i, i+1) for i in range(0, world, 2)]
    odd_pairs  = [((i+1) % world, (i+2) % world) for i in range(0, world, 2)]
    groups = {"even": {}, "odd": {}}
    for a, b in even_pairs:
        g = dist.new_group([a, b]); groups["even"][a] = g; groups["even"][b] = g
    for a, b in odd_pairs:
        g = dist.new_group([a, b]); groups["odd"][a]  = g; groups["odd"][b]  = g
    return groups

@torch.no_grad()
def consensus_pair_avg_mu_(mu: torch.Tensor, group, device_id):
    tmp = mu.contiguous()
    torch.cuda.synchronize(device=device_id)
    dist.all_reduce(tmp, op=dist.ReduceOp.SUM, group=group)
    tmp.mul_(0.5)
    mu.copy_(tmp)

# ---- data helpers ----
def make_local_loader(local_ds, batch_size, workers, epoch, steps_per_epoch,
                      shard_seed=1234, persistent=False):
    num_samples = steps_per_epoch * batch_size
    gen = torch.Generator().manual_seed(shard_seed + 9973 * epoch)
    sampler = RandomSampler(local_ds, replacement=True, num_samples=num_samples, generator=gen)
    return DataLoader(local_ds, batch_size=batch_size, sampler=sampler, shuffle=False,
                      num_workers=workers, pin_memory=True, persistent_workers=persistent,
                      drop_last=False, prefetch_factor=2 if workers > 0 else None)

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

# ================= Main (KLC–Adam fixed) =================
def main():
    rank, world_size, local_rank, device_id = setup_dist()
    torch.backends.cudnn.benchmark = True
    assert world_size == 8, f"expects 8 GPUs; got {world_size}"

    # ----- Hyper-params -----
    EPOCHS = 250
    WARMUP_EPOCHS = 5
    GLOBAL_BS = 256
    per_model_bs = max(1, GLOBAL_BS // world_size)
    workers = max(1, min(4, (os.cpu_count() or 8) // world_size))

    # Adam hyper-params
    B1, B2, EPS = 0.9, 0.99, 1e-8
    LR0 = 0.005
    LR_MIN = 0.0001

    # Prior & split weights
    alpha_i = 1.0 / world_size
    PRIOR_PREC = 1e-3  # (used only for logging; we drive precision via Adam-v̂ proxy below)
    L2_DECAY = 1e-3


    # Adam-variance → precision proxy controls
    PRIOR_SCALE = 0.3
    VAR_SCALE, VAR_EPS = 2.0, 1e-8
    PREC_CAP = 3.0             # cap precision to avoid blow-ups
    PRIOR_WARMUP_STEPS = 5000   # ramp in the prior pull over this many steps
    CLIP_NORM = 1.0             # clip grad of loss before forming g_like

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
        _ = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
    dist.barrier()

    model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)  # CPU
    replace_bn_with_gn(model, max_groups=32)
    model = model.to(device_id)
    broadcast_parameters_from_rank0(model)

    crit = nn.CrossEntropyLoss().to(device_id)
    pair_groups = build_pair_groups(world_size)

    # LR schedule ρ_t
    def lr_at_epoch(e):
        if e < WARMUP_EPOCHS:
            return LR0 * float(e + 1) / float(max(1, WARMUP_EPOCHS))
        t = (e - WARMUP_EPOCHS) / max(1, (EPOCHS - WARMUP_EPOCHS))
        return LR_MIN + 0.5*(LR0 - LR_MIN)*(1.0 + math.cos(math.pi * t))

    # ----- KLC–Adam state -----
    mu = get_flat_params(model).to(device_id)           # μ_0
    m  = torch.zeros_like(mu, device=device_id)         # m_0
    v  = torch.zeros_like(mu, device=device_id)         # v_0
    t_adam = 0
    global_step = 0

    def precision_from_vhat(v_hat: torch.Tensor) -> torch.Tensor:
        # σ^2 ≈ VAR_SCALE / (v̂ + VAR_EPS)  => precision ≈ (v̂ + VAR_EPS) / VAR_SCALE
        prec = (v_hat + VAR_EPS) / VAR_SCALE
        return torch.clamp(prec, 0.0, PREC_CAP)

    start = time.perf_counter()
    if is_main():
        print(f"[KLC–Adam • CIFAR-100 • GN • 8 clients] "
              f"bs/gpu={per_model_bs} lr0={LR0:.4f} beta1={B1} beta2={B2} prior_prec={PRIOR_PREC}")

    for epoch in range(EPOCHS):
        lr_val = lr_at_epoch(epoch)

        loader = make_local_loader(local_ds, per_model_bs, workers, epoch, steps_per_epoch,
                                   shard_seed=1234, persistent=False)
        it = iter(loader)

        for step in range(steps_per_epoch):
            images, targets = next(it)
            images = images.to(device_id, non_blocking=True)
            targets = targets.to(device_id, non_blocking=True)

            # ---------- Consensus on μ (pairwise even/odd) ----------
            round_id = epoch * steps_per_epoch + (step + 1)
            group = pair_groups["even" if (round_id % 2 == 0) else "odd"][rank]
            dist.barrier(device_ids=[device_id])
            consensus_pair_avg_mu_(mu, group, device_id)

            # ---------- Local log-likelihood gradient ----------
            mu.mul_(1.0 - lr_val*L2_DECAY)
            set_flat_params(model, mu)
            model.zero_grad(set_to_none=True)
            logits = model(images)
            loss = crit(logits, targets)
            loss.backward()

            # clip grad to avoid early spikes
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)

            grad_loss = get_flat_grads(model)  # ∇ loss
            g_like = -grad_loss                # ∇ log p(X|θ) = -∇ loss

            # ---------- Adam stats ----------
            t_adam += 1
            m.mul_(B1).add_(g_like, alpha=(1.0 - B1))
            v.mul_(B2).addcmul_(g_like, g_like, value=(1.0 - B2))
            m_hat = m / (1.0 - (B1 ** t_adam))
            v_hat = v / (1.0 - (B2 ** t_adam))

            # precision proxy and prior pull (ramp in over first K steps)
            prec = precision_from_vhat(v_hat)
            ramp = min(1.0, float(global_step + 1) / float(PRIOR_WARMUP_STEPS))
            prior_pull = - PRIOR_SCALE * alpha_i * (prec * mu) * ramp

            # total direction in mean space
            g = m_hat + prior_pull
            #g.add_(mu, alpha=-L2_DECAY)

            # safe denom
            denom = v_hat.sqrt().add_(1e-8)
            mu.addcdiv_(g, denom, value=lr_val)  # ascend ELBO (log-likelihood + prior)

            global_step += 1

        # ---- Eval ----
        if (epoch + 1) % 20 == 0 or (epoch + 1) == EPOCHS:
            set_flat_params(model, mu)
            test_sampler.set_epoch(epoch + 1)
            tr_loss, tr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
            te_loss, te_acc = distributed_eval_from_loader(model, test_loader, device_id)
            if is_main():
                print(f"Epoch {epoch + 1:03d}/{EPOCHS} | lr={lr_val:.4e} | "
                      f"train {tr_loss:.4f}/{tr_acc:.2f}%  test {te_loss:.4f}/{te_acc:.2f}%")

    # ----- Final -----
    dist.barrier(device_ids=[device_id])
    set_flat_params(model, mu)
    test_sampler.set_epoch(EPOCHS)
    ftr_loss, ftr_acc = distributed_eval_from_loader(model, train_eval_loader, device_id)
    fte_loss, fte_acc = distributed_eval_from_loader(model, test_loader, device_id)
    if is_main():
        print("\n=== Final Results (KLC–Adam • CIFAR-100 • GN • non-IID • 8 clients) ===")
        print(f"Train {ftr_loss:.4f}/{ftr_acc:.2f}% | Test {fte_loss:.4f}/{fte_acc:.2f}%")
        print(f"Total time: {(time.perf_counter() - start) / 60:.1f} min")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
