"""CKASnet: U-shape network composed of stacked CKAS/ablation blocks.

Implements paper Section 3.1:

  - Stem (1x1 + BN + ReLU)
  - 4 encoder levels, each = 2 CKAS blocks (per Section 3.1)
  - 4 downsample blocks between encoder levels (Fig 2a)
  - 4 decoder levels: Upsample -> skip-add (element-wise) -> 2 CKAS blocks
  - 1x1 classifiers at every level for deep supervision (Section 3.4)
  - Skip connections: paper Section 3.1 says "element-wise addition" for
    fusing deep upsampled features with shallow encoder features.

Key departure from typical U-Net:
  - Concatenation is NOT used for skip connections.
  - Encoder channels == decoder channels at each level; they are added
    element-wise (same as ResNet / inverted-bottleneck skip).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .blocks import Stem, Downsample, Upsample
from .ckas_block import build_block, InferenceCKASBlock


class CKASNet(nn.Module):
    """5-level U-shape encoder-decoder with deep supervision.

    Args:
        in_ch:            input image channels (1 for CT/MR).
        num_classes:      number of segmentation classes (excludes background).
        base_ch:          base channel width, default 32 (paper Section 3.1).
        block_variant:    one of K3 / K3_and_K7 / K3_Bilinear_K7 / K3_CKAS_K7.
        deep_supervision: if True, expose intermediate classifier outputs.
    """

    def __init__(self, in_ch: int = 1, num_classes: int = 8,
                 base_ch: int = 32, block_variant: str = "K3_CKAS_K7",
                 deep_supervision: bool = True):
        super().__init__()
        self.in_ch = in_ch
        self.num_classes = num_classes
        self.base_ch = base_ch
        self.block_variant = block_variant
        self.deep_supervision = deep_supervision

        # 5 channel widths for the 5 spatial levels (level 0 = highest res)
        chs = [base_ch * (2 ** i) for i in range(5)]  # [32,64,128,256,512]

        self.stem = Stem(in_ch, chs[0])

        # ------------------------------------------------------------------
        # Encoder: 4 levels, each starts with a downsample (except level 0
        # which is fed directly by the stem) followed by 2 CKAS blocks.
        # ------------------------------------------------------------------
        self.downs = nn.ModuleList()
        self.enc_blocks = nn.ModuleList()
        prev = chs[0]
        for ch in chs[1:]:
            self.downs.append(Downsample(prev, ch))
            self.enc_blocks.append(nn.ModuleList(
                [build_block(block_variant, ch),
                 build_block(block_variant, ch)]
            ))
            prev = ch

        # ------------------------------------------------------------------
        # Decoder: 4 levels.
        # Each: Upsample -> element-wise addition with encoder skip -> 2 CKAS blocks.
        # Per paper Section 3.1: "element-wise addition is employed to fuse
        # the deep features obtained from upsampling with the shallow features".
        # Unlike U-Net, channels are NOT concatenated; encoder channels at
        # each level equal decoder channels (no projection needed).
        # ------------------------------------------------------------------
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(len(chs) - 1, 0, -1):
            cur = chs[i]
            skip_ch = chs[i - 1]   # same as cur after halving
            assert skip_ch == cur // 2
            self.ups.append(Upsample(cur, skip_ch))
            self.dec_blocks.append(nn.ModuleList(
                [build_block(block_variant, skip_ch),
                 build_block(block_variant, skip_ch)]
            ))

        # ------------------------------------------------------------------
        # 5 deep-supervision classifiers (Section 3.4). Each outputs
        # num_classes at the corresponding level's resolution.
        # ------------------------------------------------------------------
        self.classifiers = nn.ModuleList([
            nn.Conv2d(chs[i], num_classes, 1) for i in range(5)
        ])

    # ------------------------------------------------------------------
    # Forward pass (single, clean)
    # ------------------------------------------------------------------
    def forward(self, x):
        s = self.stem(x)                                          # (B,32,H,W)

        # ---- encoder ----
        level_feats: List[torch.Tensor] = [s]
        f = s
        for down, blocks in zip(self.downs, self.enc_blocks):
            f = down(f)
            for blk in blocks:
                f = blk(f)
            level_feats.append(f)

        # ---- decoder ----
        # Paper Section 3.1: "element-wise addition" skip connections.
        # Unlike U-Net, we add upsampled features and encoder features
        # directly (same channel count after upsample halves channels).
        dec_feats: List[torch.Tensor] = [level_feats[-1]]
        x_dec = level_feats[-1]
        for i, (up, blocks) in enumerate(zip(self.ups, self.dec_blocks)):
            skip_idx = len(level_feats) - 2 - i
            d = up(x_dec)                          # (B, skip_ch, 2H, 2W)
            d = d + level_feats[skip_idx]          # element-wise addition
            for blk in blocks:
                d = blk(d)
            dec_feats.append(d)
            x_dec = d

        # dec_feats: [bottleneck (level 4), ..., level 0]
        # Reverse to ascending spatial resolution order (level 0 first).
        ds_feats = list(reversed(dec_feats))

        if not self.deep_supervision:
            return self.classifiers[0](ds_feats[0])

        outputs = [cls(f) for cls, f in zip(self.classifiers, ds_feats)]
        return outputs  # list of 5 logits; outputs[0] = final prediction

    # ------------------------------------------------------------------
    # Inference-time model surgery (paper Section 3.5): drop the CKAS
    # attention path and use a frozen 7x7 DW conv per CKAS block.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def to_inference(self) -> "CKASNet":
        """Return a copy of this model where every CKAS block has been
        replaced by an InferenceCKASBlock with a materialised 7x7 DW conv.
        """
        import copy
        new = copy.deepcopy(self)
        new._replace_ckas_with_inference()
        return new

    def _replace_ckas_with_inference(self) -> None:
        for blocks in list(self.enc_blocks) + list(self.dec_blocks):
            for i, blk in enumerate(blocks):
                if hasattr(blk, "export_inference_block"):
                    blocks[i] = blk.export_inference_block()


def build_ckasnet(num_classes: int, block_variant: str = "K3_CKAS_K7",
                  base_ch: int = 32) -> CKASNet:
    return CKASNet(in_ch=1, num_classes=num_classes, base_ch=base_ch,
                   block_variant=block_variant, deep_supervision=True)
