"""Predict on the ACDC test set with a trained CKASnet checkpoint and
save a small grid of (image, ground-truth, prediction) overlays.

Use:
    python -m ckasnet.scripts.predict_viz \
        --dataset acdc --variant K3_CKAS_K7 \
        --ckpt ckasnet/checkpoints/acdc_k3_ckas_k7/best.pt \
        --out ckasnet/checkpoints/acdc_k3_ckas_k7/viz.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ckasnet.models.ckasnet import build_ckasnet
from ckasnet.datasets.loader import build_dataset


def pad_to_multiple(t: torch.Tensor, m: int = 32) -> torch.Tensor:
    _, _, h, w = t.shape
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    return F.pad(t, (0, pw, 0, ph), mode="reflect")


def colorize(label: np.ndarray) -> np.ndarray:
    """Map class ids (0,1,2,3) to RGB for visualization."""
    pal = np.array([
        [0, 0, 0],        # bg
        [255, 0, 0],      # 1
        [0, 255, 0],      # 2
        [0, 0, 255],      # 3
    ], dtype=np.uint8)
    return pal[label]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--variant", default="K3_CKAS_K7")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num", type=int, default=8)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    data_root = {
        "acdc": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC",
        "synapse": "/home/ubuntu/test1/zuiyouhua/ckasnet/data/Synapse",
    }[args.dataset]
    test_ds = build_dataset(args.dataset, data_root, "test",
                             augment=False, img_size=None)
    print(f"test slices: {len(test_ds)}")

    # Load a slice count evenly spaced.
    idxs = np.linspace(0, len(test_ds) - 1, args.num).astype(int)

    model = build_ckasnet(args.variant).to(args.device)
    sd = torch.load(args.ckpt, map_location=args.device, weights_only=True)
    model.load_state_dict(sd["model"])
    model.eval()

    fig, axes = plt.subplots(args.num, 3, figsize=(9, 3 * args.num))
    if args.num == 1:
        axes = np.array([axes])
    for row, idx in enumerate(idxs):
        img_t, lab_t = test_ds[idx]
        img = img_t.numpy()[0]
        lab = lab_t.numpy()
        with torch.no_grad():
            x = img_t.unsqueeze(0).to(args.device).float()
            x = pad_to_multiple(x, 32)
            logits = model(x)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            pred = logits.argmax(1)[0].cpu().numpy()
            # Crop prediction back to original size.
            H, W = lab.shape
            pred = pred[:H, :W]
            lab_v = lab[:H]
            img_v = img[:H]

        axes[row, 0].imshow(img_v, cmap="gray")
        axes[row, 0].set_title(f"img idx={idx}")
        axes[row, 1].imshow(colorize(lab_v))
        axes[row, 1].set_title("GT")
        axes[row, 2].imshow(colorize(pred))
        axes[row, 2].set_title("pred")
        for c in range(3):
            axes[row, c].axis("off")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()