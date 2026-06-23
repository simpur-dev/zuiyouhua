"""Dataset loaders for Synapse multi-organ CT and ACDC cardiac MRI.

Expected layout after preprocessing (handled by
preprocess_synapse.py / preprocess_acdc.py):

    data/Synapse/train/img/img0001_slice000.npy   (18 cases)
    data/Synapse/train/label/img0001_slice000.npy
    data/Synapse/test/...                          (12 cases)
    data/ACDC/{train,val,test}/img/*.npy
    data/ACDC/{train,val,test}/label/*.npy

Per the paper:
  - Training input resolution: 224x224 (random rotation + flip augmentation).
  - Testing: original resolution (Synapse 512x512, ACDC ~).
"""
from __future__ import annotations

import os
from glob import glob
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def _resize_slice(arr: np.ndarray, H: int, W: int, is_label: bool) -> np.ndarray:
    import cv2
    interp = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    return cv2.resize(arr, (W, H), interpolation=interp)


def _normalize_ct(img: np.ndarray) -> np.ndarray:
    """Synapse CT: clip to [-125, 275] HU, then 0-1 normalise (TransUNet)."""
    img = np.clip(img, -125.0, 275.0)
    img = (img + 125.0) / 400.0
    return img.astype(np.float32)


def _normalize_mr(img: np.ndarray) -> np.ndarray:
    """ACDC MR: per-image z-score on non-zero voxels, then clip to [-1,1]."""
    fg = img[img > 0]
    if fg.size > 0:
        m = fg.mean()
        s = fg.std() + 1e-8
        img = (img - m) / s
    img = np.clip(img, -5.0, 5.0) / 5.0
    return img.astype(np.float32)


def _augment_pair(img: np.ndarray, lab: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Random rotation (0/90/180/270) + H/V flip (paper TransUNet recipe)."""
    k = np.random.randint(0, 4)
    if k:
        img = np.rot90(img, k=k).copy()
        lab = np.rot90(lab, k=k).copy()
    if np.random.rand() < 0.5:
        img = img[:, ::-1].copy()
        lab = lab[:, ::-1].copy()
    if np.random.rand() < 0.5:
        img = img[::-1, :].copy()
        lab = lab[::-1, :].copy()
    return img, lab


class SynapseDataset(Dataset):
    """Synapse multi-organ CT (8 organs + background = 9 classes).

    Args:
        root:       path to data/Synapse.
        split:      'train' or 'test'.
        img_size:   target (H, W) for the *training* split. The test split
                    is loaded at the original resolution per paper protocol.
        num_classes: paper uses 9 (8 organs + bg).
        augment:    enable random rotation + flip (training only).
        ignore_index: background label value (paper uses 0).
    """

    def __init__(self, root: str, split: str = "train",
                 img_size: Tuple[int, int] = (224, 224),
                 num_classes: int = 9, augment: bool = True,
                 ignore_index: int = 0):
        self.root = root
        self.split = split
        self.img_size = img_size
        self.num_classes = num_classes
        self.augment = augment
        self.ignore_index = ignore_index

        self.img_dir = os.path.join(root, split, "img")
        self.lab_dir = os.path.join(root, split, "label")
        self.files = sorted(glob(os.path.join(self.img_dir, "*.npy")))
        if not self.files:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        name = os.path.basename(path)
        img = np.load(path).astype(np.float32)
        lab = np.load(os.path.join(self.lab_dir, name)).astype(np.int64)

        # Resize to img_size whenever one is provided (train and val).
        # At inference time, callers pass img_size=None to keep native res.
        if self.img_size is not None:
            H, W = self.img_size
            if img.shape != (H, W):
                img = _resize_slice(img, H, W, is_label=False)
                lab = _resize_slice(lab, H, W, is_label=True)

        img = _normalize_ct(img)

        if self.augment:
            img, lab = _augment_pair(img, lab)

        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        lab = torch.from_numpy(lab)
        return img, lab


class ACDCDataset(Dataset):
    """ACDC cardiac MRI (3 structures + background = 4 classes)."""

    def __init__(self, root: str, split: str = "train",
                 img_size: Tuple[int, int] = (224, 224),
                 num_classes: int = 4, augment: bool = True,
                 ignore_index: int = 0):
        self.root = root
        self.split = split
        self.img_size = img_size
        self.num_classes = num_classes
        self.augment = augment
        self.ignore_index = ignore_index

        self.img_dir = os.path.join(root, split, "img")
        self.lab_dir = os.path.join(root, split, "label")
        self.files = sorted(glob(os.path.join(self.img_dir, "*.npy")))
        if not self.files:
            raise FileNotFoundError(f"No images found in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        name = os.path.basename(path)
        img = np.load(path).astype(np.float32)
        lab = np.load(os.path.join(self.lab_dir, name)).astype(np.int64)

        if self.img_size is not None:
            H, W = self.img_size
            if img.shape != (H, W):
                img = _resize_slice(img, H, W, is_label=False)
                lab = _resize_slice(lab, H, W, is_label=True)

        img = _normalize_mr(img)

        if self.augment:
            img, lab = _augment_pair(img, lab)

        img = torch.from_numpy(img).unsqueeze(0)
        lab = torch.from_numpy(lab)
        return img, lab


def build_dataset(name: str, root: str, split: str,
                  img_size: Tuple[int, int] = (224, 224),
                  augment: Optional[bool] = None
                  ) -> Dataset:
    name = name.lower()
    if name == "synapse":
        ds_cls = SynapseDataset
        num_classes = 9
    elif name == "acdc":
        ds_cls = ACDCDataset
        num_classes = 4
    else:
        raise ValueError(f"Unknown dataset: {name}")
    if augment is None:
        augment = split == "train"
    return ds_cls(root=root, split=split, img_size=img_size,
                  num_classes=num_classes, augment=augment)
