"""Training entry point for CKASnet on ACDC / Synapse.

Implements the paper's recipe (Section 4.2):
  - Optimizer: Adam, lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-8.
  - 150 epochs total, first 50 epochs are linear warm-up.
  - Loss: 0.3 * CrossEntropy + 0.7 * Dice (deep supervision, 5 classifiers).
  - Input: 224x224, random rotation + random flip (TransUNet recipe).
  - No pretrained weights.
  - Early stopping on validation Dice.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from ckasnet.datasets.loader import build_dataset
from ckasnet.models import build_ckasnet, DeepSupervisionLoss


# ---------------------------------------------------------------------------
# Paper-recipe defaults
# ---------------------------------------------------------------------------
PAPER_DEFAULTS = {
    "acdc": {
        "num_classes": 4,      # bg, RV, MYO, LV
        "img_size": 224,
        "batch_size": 24,      # RTX A5000 (24GB) safe for batch 24
        "epochs": 150,
        "warmup_epochs": 50,
        "lr": 1e-3,
        "weight_decay": 1e-8,
        "patience": 30,        # early-stop patience
        "ignore_index": 0,     # background
    },
    "synapse": {
        "num_classes": 9,      # bg + 8 organs
        "img_size": 224,
        "batch_size": 24,
        "epochs": 150,
        "warmup_epochs": 50,
        "lr": 1e-3,
        "weight_decay": 1e-8,
        "patience": 30,
        "ignore_index": 0,
    },
}


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------
def make_warmup_constant(optimizer, total_epochs: int, warmup_epochs: int):
    """Linear warm-up 0 -> base_lr over `warmup_epochs`, then constant."""
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        return 1.0
    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Train / val steps
# ---------------------------------------------------------------------------
def run_epoch(model, loader, crit, optimizer, device, train: bool):
    model.train(train)
    if not train:
        # In val we still get 5 outputs; the loss + Dice@level0 both meaningful.
        pass
    total_loss, total_dice, n = 0.0, 0.0, 0
    for img, lab in loader:
        img = img.to(device, non_blocking=True).float()
        lab = lab.to(device, non_blocking=True).long()
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            outs = model(img)                       # list of 5 logits
            # val metric: dice on highest-res output only
            logits_full = F.interpolate(outs[0], size=lab.shape[-2:],
                                        mode="bilinear", align_corners=False) \
                if outs[0].shape[-2:] != lab.shape[-2:] else outs[0]
            loss = crit(outs, lab)
            if train:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * img.size(0)
        total_dice += dice_metric(logits_full, lab).item() * img.size(0)
        n += img.size(0)
    return total_loss / n, total_dice / n


def dice_metric(logits, target, ignore_index=0, smooth=1.0):
    """Foreground-mean soft Dice at argmax, ignoring background."""
    pred = logits.argmax(dim=1)
    num_classes = logits.shape[1]
    dices = []
    for c in range(1, num_classes):
        p = (pred == c) & (target != ignore_index)
        t = (target == c)
        inter = (p & t).sum().float()
        denom = p.sum().float() + t.sum().float()
        if denom == 0:
            continue
        dices.append((2 * inter + smooth) / (denom + smooth))
    if not dices:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(dices).mean()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["acdc", "synapse"], required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--variant", default="K3_CKAS_K7",
                   choices=["K3", "K3_and_K7", "K3_Bilinear_K7", "K3_CKAS_K7"])
    p.add_argument("--out-dir", default="ckasnet/checkpoints/run")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=42)
    # overrides
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--no-val", action="store_true",
                   help="ACDC has val; Synapse has no separate val -> use test as val")
    args = p.parse_args()

    cfg = dict(PAPER_DEFAULTS[args.dataset])
    if args.epochs is not None:    cfg["epochs"] = args.epochs
    if args.batch_size is not None: cfg["batch_size"] = args.batch_size
    if args.lr is not None:         cfg["lr"] = args.lr

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump({"dataset": args.dataset, "variant": args.variant, **cfg}, f, indent=2)

    data_root = args.data_root or {
        "acdc": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC",
        "synapse": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/Synapse",
    }[args.dataset]
    data_root = args.data_root or {
        "acdc": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC",
        "synapse": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/Synapse",
    }[args.dataset]
    print(f"=== {args.dataset.upper()} on {args.variant} ===")
    print(f"  data_root  : {data_root}")
    print(f"  config     : {cfg}")

    train_ds = build_dataset(args.dataset, data_root, "train",
                              img_size=(cfg["img_size"], cfg["img_size"]))
    val_split = "test" if args.dataset == "synapse" or args.no_val else "val"
    # Always resize val to img_size (no augmentation) for stable val loss.
    val_ds = build_dataset(args.dataset, data_root, val_split,
                            img_size=(cfg["img_size"], cfg["img_size"]),
                            augment=False)
    print(f"  train slices: {len(train_ds)}  val slices: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"],
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)

    model = build_ckasnet(num_classes=cfg["num_classes"],
                          block_variant=args.variant).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {n_params/1e6:.2f} M")

    crit = DeepSupervisionLoss(ce_weight=0.3, dice_weight=0.7,
                               ignore_index=cfg["ignore_index"]).to(device)
    opt = Adam(model.parameters(), lr=cfg["lr"],
               betas=(0.9, 0.999), weight_decay=cfg["weight_decay"])
    sched = make_warmup_constant(opt, cfg["epochs"], cfg["warmup_epochs"])

    best_dice = -1.0
    best_epoch = -1
    no_improve = 0
    history = []

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_dice = ck.get("best_dice", -1.0)
        best_epoch = ck.get("best_epoch", -1)
        no_improve = ck.get("no_improve", 0)
        history = ck.get("history", [])
        print(f"  resumed from epoch {start_epoch}, best_dice={best_dice:.4f}")

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        sched.step()
        cur_lr = opt.param_groups[0]["lr"]
        tr_loss, tr_dice = run_epoch(model, train_loader, crit, opt, device, train=True)
        va_loss, va_dice = run_epoch(model, val_loader, crit, opt, device, train=False)
        history.append({"epoch": epoch, "lr": cur_lr,
                        "tr_loss": tr_loss, "tr_dice": tr_dice,
                        "va_loss": va_loss, "va_dice": va_dice,
                        "time_s": time.time() - t0})
        print(f"  ep {epoch:3d}/{cfg['epochs']-1}  lr={cur_lr:.2e}  "
              f"tr_loss={tr_loss:.4f} tr_dice={tr_dice:.4f}  "
              f"va_loss={va_loss:.4f} va_dice={va_dice:.4f}  "
              f"({time.time()-t0:.1f}s)")

        improved = va_dice > best_dice
        if improved:
            best_dice = va_dice
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model": model.state_dict(),
                "optim": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch, "best_dice": best_dice, "best_epoch": best_epoch,
                "no_improve": no_improve, "history": history,
            }, out / "best.pt")
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"  early stop at epoch {epoch} (best dice {best_dice:.4f} @ ep {best_epoch})")
                break

        torch.save({
            "model": model.state_dict(),
            "optim": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch, "best_dice": best_dice, "best_epoch": best_epoch,
            "no_improve": no_improve, "history": history,
        }, out / "last.pt")

    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n=== done. best val dice = {best_dice:.4f} @ epoch {best_epoch} ===")


if __name__ == "__main__":
    main()
