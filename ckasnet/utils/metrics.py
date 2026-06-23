"""Evaluation metrics: Dice Similarity Coefficient and HD95.

Operates on a 3D volume (multiple slices stacked) so the test phase can
match the paper's "train 2D, test 3D" protocol.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from surface_distance import compute_surface_distances, compute_surface_robust_hausdorff


def _to_onehot(seg: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((num_classes, *seg.shape), dtype=np.uint8)
    for c in range(num_classes):
        out[c] = (seg == c).astype(np.uint8)
    return out


def dice_per_class(pred: np.ndarray, gt: np.ndarray,
                   num_classes: int, ignore_index: int = 0) -> np.ndarray:
    """Compute per-class Dice, returning array of length num_classes.

    ``ignore_index`` is the background label; its Dice is also reported but
    not used as primary metric.
    """
    p = _to_onehot(pred, num_classes).reshape(num_classes, -1).astype(np.float32)
    g = _to_onehot(gt, num_classes).reshape(num_classes, -1).astype(np.float32)
    inter = (p * g).sum(axis=1)
    denom = p.sum(axis=1) + g.sum(axis=1)
    dice = np.where(denom > 0,
                    2.0 * inter / np.maximum(denom, 1e-6),
                    np.nan)
    return dice  # percentage if input in [0, num_classes)


def hd95_per_class(pred: np.ndarray, gt: np.ndarray,
                   spacing: tuple = (1.0, 1.0)) -> np.ndarray:
    """Per-class 95th percentile Hausdorff distance in mm."""
    num_classes = int(max(pred.max(), gt.max())) + 1
    out = np.full(num_classes, np.nan, dtype=np.float32)
    for c in range(1, num_classes):  # skip background
        p = (pred == c).astype(np.uint8)
        g = (gt == c).astype(np.uint8)
        if p.sum() == 0 and g.sum() == 0:
            out[c] = np.nan
            continue
        if p.sum() == 0 or g.sum() == 0:
            out[c] = 373.13  # sentinel for missing class
            continue
        try:
            sd = compute_surface_distances(g, p, spacing)
            out[c] = compute_surface_robust_hausdorff(sd, 95)
        except Exception:
            out[c] = np.nan
    return out


def aggregate_3d(volumes_pred: List[np.ndarray], volumes_gt: List[np.ndarray],
                 num_classes: int, spacing: tuple = (1.0, 1.0)
                 ) -> Dict[str, float]:
    """Stack per-slice predictions into per-volume arrays, then compute
    volume-level Dice and HD95, average over volumes.

    Returns dict with:
        dsc_per_class: list of length num_classes (percentage, no NaN)
        dsc_mean: mean over foreground classes
        hd95_per_class: list
        hd95_mean: mean over foreground classes
    """
    dsc_all = []
    hd_all = []
    for vp, vg in zip(volumes_pred, volumes_gt):
        dsc = dice_per_class(vp, vg, num_classes)
        hd = hd95_per_class(vp, vg, spacing)
        dsc_all.append(dsc)
        hd_all.append(hd)
    dsc_arr = np.stack(dsc_all) * 100.0  # percentage
    hd_arr = np.stack(hd_all)
    # mean over foreground classes only
    fg = list(range(1, num_classes))
    return {
        "dsc_per_class": np.nanmean(dsc_arr, axis=0).tolist(),
        "dsc_mean": float(np.nanmean(dsc_arr[:, fg])),
        "hd95_per_class": np.nanmean(hd_arr, axis=0).tolist(),
        "hd95_mean": float(np.nanmean(hd_arr[:, fg])),
    }


def aggregate_2d(slices_pred: List[np.ndarray], slices_gt: List[np.ndarray],
                 num_classes: int) -> Dict[str, float]:
    """2D variant (slice-level). Used for ACDC where paper averages per slice."""
    dsc_all = []
    for p, g in zip(slices_pred, slices_gt):
        d = dice_per_class(p, g, num_classes) * 100.0
        dsc_all.append(d)
    arr = np.stack(dsc_all)
    fg = list(range(1, num_classes))
    return {
        "dsc_per_class": np.nanmean(arr, axis=0).tolist(),
        "dsc_mean": float(np.nanmean(arr[:, fg])),
    }
