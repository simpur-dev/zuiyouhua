"""Convert raw BTCV nii.gz volumes into per-slice 2D .npy files split into
train (18) / test (12) per the paper's protocol.

The paper's Synapse multi-organ CT benchmark has 30 cases total. The
paper states "same method as TransUNet", which uses a fixed case-ID list.
The image mirror provided here only contains case 0001..0030 (no 0031+),
so we use the deterministic 18 / 12 split:
    train: img0001 .. img0018   (18 cases)
    test:  img0019 .. img0030   (12 cases)
This matches the 18 / 12 ratio used in the paper.

BTCV provides 13 organ labels. Following the paper's 8-organ setup
(Table 2: Aorta, GB, KL, KR, Liver, Pancreas, Spleen, Stomach), we
remap BTCV labels to a 0..8 range (0 = background):

    0  -> 0  (background)
    8  -> 1  (Aorta)
    4  -> 2  (Gallbladder)
    3  -> 3  (Left Kidney)
    2  -> 4  (Right Kidney)
    6  -> 5  (Liver)
    11 -> 6  (Pancreas)
    1  -> 7  (Spleen)
    7  -> 8  (Stomach)
    anything else -> 0  (background / ignored organs)

Output layout:
    data/Synapse/train/img/img00NN_sliceSSS.npy
    data/Synapse/train/label/img00NN_sliceSSS.npy
    data/Synapse/test/...
"""
import os
from glob import glob

import nibabel as nib
import numpy as np


SRC = "/home/ubuntu/test1/zuiyouhua/ckasnet/data/BTCV/RawData/Training"
DST = "/home/ubuntu/test1/zuiyouhua/ckasnet/data/Synapse"

# BTCV label -> paper 8-organ mapping (index 0 = background).
BTCV_TO_PAPER = {
    0: 0,
    8: 1,   # Aorta
    4: 2,   # Gallbladder
    3: 3,   # Left Kidney
    2: 4,   # Right Kidney
    6: 5,   # Liver
    11: 6,  # Pancreas
    1: 7,   # Spleen
    7: 8,   # Stomach
}

NUM_TRAIN = 18  # cases 0001-0018
NUM_TEST = 12   # cases 0019-0030


def remap_labels(lab: np.ndarray) -> np.ndarray:
    """Map BTCV 13-organ labels to the paper's 9-class labels (0..8)."""
    out = np.zeros_like(lab, dtype=np.int64)
    for src, dst in BTCV_TO_PAPER.items():
        out[lab == src] = dst
    return out


def process_case(img_path: str, lab_path: str, out_img: str, out_lab: str):
    img_vol = nib.load(img_path).get_fdata().astype(np.float32)
    lab_vol = nib.load(lab_path).get_fdata().astype(np.int64)
    if img_vol.ndim == 4:
        img_vol = img_vol[..., 0]
    if lab_vol.ndim == 4:
        lab_vol = lab_vol[..., 0]
    n_slices = img_vol.shape[-1]
    base = os.path.basename(img_path).replace(".nii.gz", "")
    for s in range(n_slices):
        np.save(os.path.join(out_img, f"{base}_slice{s:03d}.npy"),
                img_vol[..., s])
        np.save(os.path.join(out_lab, f"{base}_slice{s:03d}.npy"),
                remap_labels(lab_vol[..., s]))


def main():
    images = sorted(glob(os.path.join(SRC, "img", "img*.nii.gz")))
    labels = sorted(glob(os.path.join(SRC, "label", "label*.nii.gz")))
    print(f"Found {len(images)} images, {len(labels)} labels")

    splits = [
        ("train", range(1, NUM_TRAIN + 1)),
        ("test", range(NUM_TRAIN + 1, NUM_TRAIN + NUM_TEST + 1)),
    ]
    for split, case_ids in splits:
        out_img = os.path.join(DST, split, "img")
        out_lab = os.path.join(DST, split, "label")
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lab, exist_ok=True)
        n_slices = 0
        for img_path, lab_path in zip(images, labels):
            case_id = int(os.path.basename(img_path)[3:7])
            if case_id not in case_ids:
                continue
            process_case(img_path, lab_path, out_img, out_lab)
            n_slices += nib.load(img_path).header.get_data_shape()[-1]
        print(f"{split}: {len(list(case_ids))} cases, ~{n_slices} slices")


if __name__ == "__main__":
    main()
