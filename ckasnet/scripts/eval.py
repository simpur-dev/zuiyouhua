"""Evaluation script for CKASnet (paper Section 4.1 / 4.2).

Metrics: batch-averaged Dice (DSC) per-slice (matches train.py dice_metric),
and per-class global DSC + HD95.
Uses DataLoader at training resolution (224x224) to match train.py exactly.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from ckasnet.datasets.loader import build_dataset
from ckasnet.models import build_ckasnet


CLASS_NAMES = {
    4:  ["bg", "RV", "MYO", "LV"],
    9:  ["bg", "Aorta", "GB", "KL", "KR", "Liver", "Pancreas", "Spleen", "Stomach"],
}


def per_class_dice(pred: np.ndarray, target: np.ndarray,
                   num_classes: int, smooth: float = 1.0,
                   ignore_index: int = 0) -> np.ndarray:
    """Per-class DSC with Laplace smoothing. NaN when both pred and target empty.

    Matches train.py dice_metric: background pixels are excluded via ignore_index.
    """
    out = np.zeros(num_classes, dtype=np.float64)
    for c in range(1, num_classes):
        p = (pred == c) & (target != ignore_index)
        t = (target == c)
        inter = np.logical_and(p, t).sum()
        denom = p.sum() + t.sum()
        out[c] = float("nan") if denom == 0 else (2.0 * inter + smooth) / (denom + smooth)
    return out


def per_class_hd95(pred: np.ndarray, target: np.ndarray,
                   num_classes: int) -> np.ndarray:
    """95th-percentile Hausdorff distance per foreground class, in pixels."""
    from scipy.ndimage import distance_transform_edt
    out = np.zeros(num_classes, dtype=np.float64)
    for c in range(1, num_classes):
        p = (pred == c).astype(bool)
        t = (target == c).astype(bool)
        if not p.any() or not t.any():
            out[c] = float("nan")
            continue
        dt_t = distance_transform_edt(~t)
        dt_p = distance_transform_edt(~p)
        out[c] = max(np.percentile(dt_t[p], 95), np.percentile(dt_p[t], 95))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["acdc", "synapse"], required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--variant", default="K3_CKAS_K7",
                   choices=["K3", "K3_and_K7", "K3_Bilinear_K7", "K3_CKAS_K7"])
    p.add_argument("--split", default="test")
    p.add_argument("--num-classes", type=int, required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--inference", default="full", choices=["ckas", "full"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-metrics", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    _ds_map = {"acdc": "ACDC", "synapse": "Synapse"}
    _default = (f"/home/ubuntu/test1/zuiyouhua/ckasnet/data/"
                f"{_ds_map.get(args.dataset, args.dataset.capitalize())}")
    data_root = args.data_root or _default

    model = build_ckasnet(num_classes=args.num_classes,
                          block_variant=args.variant).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    if args.inference == "ckas":
        print("  applying Section 3.5 inference surgery")
        model = model.to_inference().to(device).eval()

    # Paper Section 4.4: Synapse test "restored to original 512x512 resolution"
    # ACDC test "uniformly treated as 224x224" (already close to native)
    use_native = (args.dataset == "synapse" and args.split == "test")
    test_size = (512, 512) if use_native else (224, 224)
    test_ds = build_dataset(args.dataset, data_root, args.split,
                           img_size=test_size, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    print(f"=== {args.dataset.upper()} {args.split}: {len(test_ds)} slices ===")
    print(f"  ckpt={args.ckpt}  inference={args.inference}  batch={args.batch_size}")

    # Batch-averaged DSC: one dice value per slice, mean across slices
    # (matches train.py dice_metric)
    batch_dice_values = []  # [epoch_avg] per slice
    hd95_values = []

    # Per-class global DSC: accumulate across all slices
    inter_sum = np.zeros(args.num_classes, dtype=np.float64)
    card_sum = np.zeros(args.num_classes, dtype=np.float64)

    total = min(args.limit, len(test_ds)) if args.limit else len(test_ds)
    processed = 0

    for batch_idx, (img, lab) in enumerate(test_loader):
        if processed >= total:
            break
        B = img.size(0)
        actual = min(B, total - processed)
        img = img.to(device).float()
        lab_np = lab.numpy().astype(np.int64)

        with torch.no_grad():
            outs = model(img)
            logits = outs[0] if isinstance(outs, (list, tuple)) else outs
        pred = logits.argmax(1).cpu().numpy()

        for b in range(actual):
            p, t = pred[b], lab_np[b]
            d = per_class_dice(p, t, args.num_classes,
                               smooth=1.0, ignore_index=0)
            h = per_class_hd95(p, t, args.num_classes)

            # Batch-averaged metric (matches train.py dice_metric)
            valid_d = [d[c] for c in range(1, args.num_classes) if not np.isnan(d[c])]
            valid_h = [h[c] for c in range(1, args.num_classes) if not np.isnan(h[c])]
            if valid_d:
                batch_dice_values.append(np.mean(valid_d))
            if valid_h:
                hd95_values.append(np.mean(valid_h))

            # Per-class global accumulation (for per-class DSC reporting, no smooth)
            for c in range(1, args.num_classes):
                p_mask = (p == c) & (t != 0)
                t_mask = (t == c)
                if p_mask.any() or t_mask.any():
                    inter_sum[c] += int(np.logical_and(p_mask, t_mask).sum())
                    card_sum[c] += int(p_mask.sum() + t_mask.sum())

            processed += 1

        if (batch_idx + 1) % 10 == 0 or processed == total:
            cur = np.mean(batch_dice_values) * 100 if batch_dice_values else 0
            print(f"  [{processed:4d}/{total}]  DSC (batch-avg): {cur:.2f}")

    class_names = CLASS_NAMES.get(args.num_classes,
                                  [str(c) for c in range(args.num_classes)])

    summary = {
        "dataset": args.dataset, "split": args.split,
        "variant": args.variant, "inference": args.inference,
        "num_slices": processed,
    }

    if not args.no_metrics:
        # Batch-averaged mean (matches train.py metric)
        summary["batch_dice_pct"] = float(np.mean(batch_dice_values)) * 100 if batch_dice_values else None
        summary["mean_hd95_px"] = float(np.mean(hd95_values)) if hd95_values else None

        # Per-class global DSC
        per_dice = {}
        for c in range(1, args.num_classes):
            if card_sum[c] > 0:
                per_dice[class_names[c]] = float(2 * inter_sum[c] / card_sum[c]) * 100.0
            else:
                per_dice[class_names[c]] = None
        summary["per_class_dice_pct"] = per_dice

    print("\n========== summary ==========")
    print(json.dumps(summary, indent=2,
                     default=lambda x: (None if isinstance(x, float)
                                        and np.isnan(x) else x)))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2,
                      default=lambda x: (None if isinstance(x, float)
                                         and np.isnan(x) else x))
        print(f"saved to {args.out_json}")


if __name__ == "__main__":
    main()
