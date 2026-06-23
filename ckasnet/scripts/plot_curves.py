"""Plot training curves (loss + Dice) from history.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="ckasnet/checkpoints/acdc_k3_ckas_k7")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run = Path(args.run)
    hist = json.load(open(run / "history.json"))
    if not hist:
        print("empty history")
        return
    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["tr_loss"] for h in hist]
    va_loss = [h["va_loss"] for h in hist]
    tr_dice = [h["tr_dice"] for h in hist]
    va_dice = [h["va_dice"] for h in hist]
    lr = [h["lr"] for h in hist]

    out = Path(args.out) if args.out else run / "curves.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, tr_loss, label="train")
    axes[0].plot(epochs, va_loss, label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [100 * x for x in tr_dice], label="train")
    axes[1].plot(epochs, [100 * x for x in va_dice], label="val")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("Dice (%)")
    axes[1].set_title("Mean Foreground Dice"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(epochs, lr, color="tab:red")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("lr")
    axes[2].set_title("Learning rate (warmup)"); axes[2].grid(alpha=0.3)

    fig.suptitle(f"CKASnet on {run.name}", y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")
    print(f"best val dice = {100 * max(va_dice):.2f}% "
          f"@ epoch {epochs[va_dice.index(max(va_dice))]}")


if __name__ == "__main__":
    main()