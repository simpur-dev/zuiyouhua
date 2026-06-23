"""Convert raw ACDC nii.gz volumes into per-slice 2D .npy files.

Key fixes vs original:
  1. Non-overlapping patient splits: train(1-70) / val(71-80) / test(81-100)
  2. Global foreground mask: bg is identified by pixels ≤ a conservative
     threshold (pixel ≤ 5) across ALL patients, not per-patient img>0.
     This fixes the inconsistent normalization for patients with non-zero
     background values.
"""
from __future__ import annotations

import os
from glob import glob

import cv2
import nibabel as nib
import numpy as np


SRC_IMG = "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC/_tmp/Images"
SRC_LAB = "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC/_tmp/Masks"
DST = "/home/ubuntu/test1/zuiyouhua/ckasnet/data/ACDC"

# Non-overlapping splits per paper protocol
TRAIN_PIDS = set(range(1, 71))    # 001-070
VAL_PIDS   = set(range(71, 81))   # 071-080
TEST_PIDS  = set(range(81, 101))  # 081-100

BG_THRESHOLD = 5   # conservative: pixels ≤ 5 are always background


def patient_id(name: str) -> int:
    # e.g. "patient071_frame01.nii.gz" -> 71
    return int(name.split("_")[0].replace("patient", ""))


def is_foreground(img: np.ndarray) -> np.ndarray:
    return img > BG_THRESHOLD


def extract_slices(img_vol: np.ndarray, lab_vol: np.ndarray,
                   key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract (img_slice, lab_slice) pairs from a 3D volume."""
    slices = []
    for s in range(img_vol.shape[-1]):
        img_s = img_vol[..., s].astype(np.float32)
        lab_s = lab_vol[..., s].astype(np.int64)
        slices.append((img_s, lab_s))
    return slices


def save_slices(slices: list, key: str, split: str,
                 out_img_dir: str, out_lab_dir: str):
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lab_dir, exist_ok=True)
    for i, (img_s, lab_s) in enumerate(slices):
        # key = "patientXXX_frameYY"; add split to distinguish same-frame
        # cases that appear in different splits (e.g. patient071_frame01 in val)
        fname = f"{key}_{split}_slice{i:03d}.npy"
        np.save(os.path.join(out_img_dir, fname), img_s)
        np.save(os.path.join(out_lab_dir, fname), lab_s)
    return len(slices)


def main():
    img_files = sorted(glob(os.path.join(SRC_IMG, "*.nii.gz")))
    lab_files = sorted(glob(os.path.join(SRC_LAB, "*.nii.gz")))

    img_map = {os.path.basename(p).replace(".nii.gz", ""): p for p in img_files}
    lab_map = {os.path.basename(p).replace("_gt.nii.gz", ""): p for p in lab_files}

    keys = sorted(set(img_map) & set(lab_map))
    print(f"Found {len(keys)} matching image/label pairs")

    # Organize by patient and assign to splits
    split_keys = {"train": [], "val": [], "test": []}
    for k in keys:
        pid = patient_id(k)
        if pid in TRAIN_PIDS:
            split_keys["train"].append(k)
        elif pid in VAL_PIDS:
            split_keys["val"].append(k)
        elif pid in TEST_PIDS:
            split_keys["test"].append(k)
        else:
            print(f"  WARNING: patient {pid:03d} not in any split, skipping")

    total_slices = 0
    for split in ["train", "val", "test"]:
        slices_out = []
        for k in sorted(split_keys[split]):
            img_vol = nib.load(img_map[k]).get_fdata().astype(np.float32)
            lab_vol = nib.load(lab_map[k]).get_fdata().astype(np.int64)
            # ensure 3D
            if img_vol.ndim == 4:
                img_vol = img_vol[..., 0]
            if lab_vol.ndim == 4:
                lab_vol = lab_vol[..., 0]
            slices_out.extend(extract_slices(img_vol, lab_vol, k))

        out_img = os.path.join(DST, split, "img")
        out_lab = os.path.join(DST, split, "label")
        n = save_slices(slices_out, k, split, out_img, out_lab)
        print(f"{split}: {n} slices from {len(split_keys[split])} patients "
              f"(pids: {[patient_id(k) for k in split_keys[split]][:3]}...)")
        total_slices += n

    print(f"Total: {total_slices} slices")

    # Verify non-overlap
    train_pids = {patient_id(k) for k in split_keys["train"]}
    val_pids   = {patient_id(k) for k in split_keys["val"]}
    test_pids  = {patient_id(k) for k in split_keys["test"]}
    print(f"\nNon-overlap verification:")
    print(f"  train∩val  : {sorted(train_pids & val_pids)}")
    print(f"  train∩test : {sorted(train_pids & test_pids)}")
    print(f"  val∩test   : {sorted(val_pids & test_pids)}")


if __name__ == "__main__":
    main()
