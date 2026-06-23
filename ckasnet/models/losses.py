"""Loss functions for CKASnet training (paper Section 3.4, Eqs. 6 & 7).

Paper Eq.(6):
  LossCE_Mi = CrossEntropy(Interpolation(Mi, Multiple_i))   for i != 1
  LossDCE  = Dice_Loss(Mi)                                  (per classifier)

Paper Eq.(7):
  Final = Avg( sum_{i=1..5} LossCE_Mi ) * 0.3 + LossDCE * 0.7

The paper text "the loss of the output matrices of the five classifiers
is averaged" together with Eq.(7) is read here as: compute per-classifier
CE and Dice for each of the 5 outputs, average across the 5 classifiers,
then combine with the 0.3 / 0.7 weights. For the highest-resolution
classifier (level 0), no interpolation is applied.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multi-class Dice loss.

    Args:
        smooth: Laplace smoothing to avoid division by zero.
        ignore_index: label value to ignore (set to -100 to disable).
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = -100):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W) ; target: (B, H, W)
        num_classes = logits.shape[1]
        prob = F.softmax(logits, dim=1)

        tgt = target.clone()
        if self.ignore_index >= 0:
            mask = (tgt != self.ignore_index)
            tgt = tgt.clamp_min(0)
        else:
            mask = torch.ones_like(tgt, dtype=torch.bool)
        oh = F.one_hot(tgt, num_classes).permute(0, 3, 1, 2).float()

        m = mask.float().unsqueeze(1)
        prob = prob * m
        oh = oh * m

        dims = (0, 2, 3)
        intersection = (prob * oh).sum(dims)
        cardinality = (prob + oh).sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class DeepSupervisionLoss(nn.Module):
    """Combined CE + Dice with deep supervision, paper Eqs. (6)-(7).

    The model is expected to return a list of 5 logits with spatial
    resolutions 1x, 2x, 4x, 8x, 16x down-sampled (level 0 is 1x).
    """

    def __init__(self, ce_weight: float = 0.3, dice_weight: float = 0.7,
                 ignore_index: int = -100):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, outputs: List[torch.Tensor],
                target: torch.Tensor) -> torch.Tensor:
        # All 5 classifiers' outputs are interpolated to the target
        # (ground-truth) resolution before computing CE + Dice, per paper
        # Section 3.4 ("Taking the matrix shape output by the first layer
        # classifier of the network as the baseline, we subject the output
        # matrix of the lower four layers of classifiers to bilinear
        # interpolation ... from bottom to top").
        H, W = target.shape[-2:]
        ce_losses, dice_losses = [], []
        for o in outputs:
            if o.shape[-2:] != (H, W):
                o_resized = F.interpolate(
                    o, size=(H, W), mode="bilinear",
                    align_corners=False,
                )
            else:
                o_resized = o
            ce_losses.append(self.ce(o_resized, target))
            dice_losses.append(self.dice(o_resized, target))

        ce_avg = torch.stack(ce_losses).mean()
        dice_avg = torch.stack(dice_losses).mean()
        return self.ce_weight * ce_avg + self.dice_weight * dice_avg
