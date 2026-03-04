import os, io, zipfile, random, argparse, time, json
from pathlib import Path

import requests
import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# -------------------------
# Model (backboned-unet)

from backboned_unet.unet import Unet


# -------------------------
# Utilities
# -------------------------
def download_and_extract_kvasir(dest_dir: Path):
    """
    Download Kvasir-SEG from the official host and extract into:
      dest_dir/
        Kvasir-SEG/
          images/
          masks/
    """
    dest_dir = Path(dest_dir)
    zip_path = dest_dir / "Kvasir-SEG.zip"
    out_dir = dest_dir / "Kvasir-SEG"
    if out_dir.exists() and (out_dir / "images").exists() and (out_dir / "masks").exists():
        print(f"[info] Kvasir-SEG already present at: {out_dir}")
        return out_dir

    url = "https://datasets.simula.no/kvasir-seg/Kvasir-SEG.zip"
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] downloading Kvasir-SEG to {zip_path} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)

    print(f"[info] extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    # Locate the extracted folder if nested
    if not (out_dir / "images").exists() or not (out_dir / "masks").exists():
        for cand in dest_dir.glob("**/images"):
            m = cand.parent / "masks"
            if m.exists():
                out_dir = cand.parent
                break

    assert (out_dir / "images").exists() and (out_dir / "masks").exists(), \
        "Kvasir-SEG folders not found after extraction."
    print(f"[info] done. dataset at: {out_dir}")
    return out_dir


def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resize_image_and_mask(img: np.ndarray, msk: np.ndarray, size: int):
    """Resize to size x size (no augmentation)."""
    img_res = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    msk_res = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
    return img_res, msk_res


def to_tensor(img: np.ndarray):
    """HWC uint8 -> CHW float32 in [0,1]."""
    t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
    return t


def mask_to_tensor(msk: np.ndarray):
    """HW uint8 {0,255}/{0,1} -> 1xHxW float32 {0,1}."""
    if msk.max() > 1:
        msk = (msk > 127).astype(np.uint8)
    return torch.from_numpy(msk[None, ...]).float()


# -------------------------
# Dataset
# -------------------------
class KvasirSeg(Dataset):
    def __init__(self, root, split_ids=None, img_size=512):
        self.root = Path(root)
        self.images = sorted((self.root / "images").glob("*"))
        self.masks  = sorted((self.root / "masks").glob("*"))
        assert len(self.images) == len(self.masks) and len(self.images) > 0, "Empty or mismatched dataset."

        name_to_mask = {p.stem: p for p in self.masks}
        pairs = []
        for img in self.images:
            m = name_to_mask.get(img.stem, None)
            if m is not None:
                pairs.append((img, m))
        self.pairs = pairs
        self.img_size = img_size

        if split_ids is not None:
            keep = set(split_ids)
            self.pairs = [(i, m) for (i, m) in self.pairs if i.stem in keep]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        img = np.array(Image.open(ip).convert("RGB"))
        msk = np.array(Image.open(mp).convert("L"))
        img, msk = resize_image_and_mask(img, msk, self.img_size)
        x = to_tensor(img)
        y = mask_to_tensor(msk)
        return x, y, ip.stem


def make_splits(all_ids, train_ratio=0.8, val_ratio=0.1, seed=1337):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(all_ids)
    n = len(perm)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    train_ids = set(perm[:n_train])
    val_ids   = set(perm[n_train:n_train + n_val])
    test_ids  = set(perm[n_train + n_val:])
    return train_ids, val_ids, test_ids


# -------------------------
# Loss & Metrics (binary)
# -------------------------
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(2,3)) + self.eps
        den = (probs.pow(2) + targets.pow(2)).sum(dim=(2,3)) + self.eps
        dice = num / den
        return 1.0 - dice.mean()


def bce_dice_loss(logits, targets, alpha=0.5):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    dice = DiceLoss()(logits, targets)
    return alpha * bce + (1 - alpha) * dice


@torch.no_grad()
def binary_metrics(logits, targets, thresh=0.5, eps=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > thresh).float()
    inter = (preds * targets).sum(dim=(2,3))
    union = preds.sum(dim=(2,3)) + targets.sum(dim=(2,3)) - inter
    dice = (2*inter + eps) / (preds.sum(dim=(2,3)) + targets.sum(dim=(2,3)) + eps)
    iou  = (inter + eps) / (union + eps)
    return dice.mean().item(), iou.mean().item()


# -------------------------
# BN -> GN replacement
# -------------------------
def _choose_groups(C: int, max_groups: int = 32) -> int:
    """Pick largest G ≤ max_groups that divides C (fallback 1)."""
    g = min(max_groups, C)
    while g > 1 and (C % g != 0):
        g -= 1
    return g

def replace_bn_with_gn(module: nn.Module, device, max_groups: int = 32):
    """
    Recursively replace BatchNorm2d/SyncBatchNorm with GroupNorm.
    Affine γ/β copied if present. Running stats are dropped.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            C = child.num_features
            G = _choose_groups(C, max_groups)
            gn = nn.GroupNorm(num_groups=G, num_channels=C, eps=child.eps, affine=child.affine).to(device)
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight.data)
                    gn.bias.copy_(child.bias.data)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, device, max_groups)


# -------------------------
# Train / Eval
# -------------------------
def train_one_epoch(model, loader, opt, device, alpha=0.5, grad_clip=None):
    model.train()
    total_loss = 0.0
    total_batches = 0
    for x, y, _ in tqdm(loader, leave=False, desc="train"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        loss = bce_dice_loss(logits, y, alpha=alpha)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        total_loss += float(loss.item())
        total_batches += 1
    return total_loss / max(total_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss, tot_dice, tot_iou, n = 0.0, 0.0, 0.0, 0
    for x, y, _ in tqdm(loader, leave=False, desc="eval"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        loss = bce_dice_loss(logits, y)
        dice, iou = binary_metrics(logits, y)
        bs = x.size(0)
        tot_loss += float(loss.item()) * bs
        tot_dice += float(dice) * bs
        tot_iou  += float(iou)  * bs
        n += bs
    return tot_loss / n, tot_dice / n, tot_iou / n


@torch.no_grad()
def save_predictions(model, loader, device, out_dir: Path, thresh=0.5):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for x, _, names in tqdm(loader, leave=False, desc="save_preds"):
        x = x.to(device, non_blocking=True)
        logits = model(x)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        probs = torch.sigmoid(logits).cpu().numpy()
        for i in range(probs.shape[0]):
            p = (probs[i,0] > thresh).astype(np.uint8) * 255
            Image.fromarray(p).save(out_dir / f"{names[i]}.png")


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    # data & model
    ap.add_argument("--data_root", type=str, default="kvasir/")
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--backbone", type=str, default="resnet34")
    ap.add_argument("--norm", type=str, default="gn", choices=["bn","gn"])
    ap.add_argument("--gn_groups", type=int, default=32, help="Max groups for GroupNorm")
    # train
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    # SGD hyperparams
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--nesterov", action="store_true")
    # optional scheduler
    ap.add_argument("--step_size", type=int, default=0, help="StepLR step size (0=off)")
    ap.add_argument("--gamma", type=float, default=0.1)
    # misc
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--save_dir", type=str, default="./runs/unet34_gn_sgd")
    ap.add_argument("--save_preds", type=str, default="")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)

    # 1) Data
    #ds_dir = download_and_extract_kvasir(Path(args.data_root))
    ds_dir = Path(args.data_root)
    all_ids = sorted([p.stem for p in (ds_dir / "images").glob("*")])
    train_ids, val_ids, test_ids = make_splits(all_ids, 0.8, 0.1, seed=args.seed)
    train_set = KvasirSeg(ds_dir, train_ids, img_size=args.img_size)
    val_set   = KvasirSeg(ds_dir, val_ids,   img_size=args.img_size)
    test_set  = KvasirSeg(ds_dir, test_ids,  img_size=args.img_size)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # 2) Model (no pretrained weights)
    model = Unet(backbone_name=args.backbone, classes=1, pretrained=False).to(device)

    # 3) Replace BN->GN if requested
    if args.norm == "gn":
        replace_bn_with_gn(model, device, max_groups=args.gn_groups)
        print(f"[norm] Replaced BatchNorm with GroupNorm (max_groups={args.gn_groups})")

    # 4) Optimizer: SGD
    opt = optim.SGD(model.parameters(),
                    lr=args.lr, momentum=args.momentum,
                    weight_decay=args.weight_decay, nesterov=args.nesterov)

    # 5) Optional StepLR scheduler
    sched = None
    if args.step_size and args.step_size > 0:
        sched = optim.lr_scheduler.StepLR(opt, step_size=args.step_size, gamma=args.gamma)

    # 6) Train
    best_val = -1.0
    best_path = Path(args.save_dir) / "best_unet34_gn_sgd.pth"
    log_path  = Path(args.save_dir) / "log.csv"
    with open(log_path, "w") as wf:
        wf.write("epoch,train_loss,val_loss,val_dice,val_iou,lr\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, opt, device)
        vl_loss, vl_dice, vl_iou = evaluate(model, val_loader, device)
        if sched is not None:
            sched.step()
        dt = time.time() - t0

        current_lr = opt.param_groups[0]["lr"]
        with open(log_path, "a") as wf:
            wf.write(f"{epoch},{tr_loss:.6f},{vl_loss:.6f},{vl_dice:.6f},{vl_iou:.6f},{current_lr:.6e}\n")

        print(f"[epoch {epoch:03d}] train_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} "
              f"| val_dice={vl_dice:.4f} val_iou={vl_iou:.4f} | lr={current_lr:.2e} | {dt:.1f}s")

        if vl_dice > best_val:
            best_val = vl_dice
            torch.save({"model": model.state_dict(),
                        "epoch": epoch,
                        "val_dice": vl_dice,
                        "val_iou": vl_iou,
                        "args": vars(args)}, best_path)
            print(f"  ↳ saved new best to {best_path} (val_dice={vl_dice:.4f})")


    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    te_loss, te_dice, te_iou = evaluate(model, test_loader, device)
    print(f"[test] loss={te_loss:.4f} dice={te_dice:.4f} iou={te_iou:.4f}")

    with open(Path(args.save_dir) / "test_metrics.json", "w") as f:
        json.dump({"loss": te_loss, "dice": te_dice, "iou": te_iou,
                   "best_val_dice": ckpt.get("val_dice", None),
                   "best_val_iou": ckpt.get("val_iou", None)}, f, indent=2)


    if args.save_preds:
        out_dir = Path(args.save_preds)
        save_predictions(model, test_loader, device, out_dir)
        print(f"[predictions] saved PNG masks to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
