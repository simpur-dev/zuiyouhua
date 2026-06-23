"""Basic building blocks: stem, downsample, upsample, double_conv.

Implements paper Figure 2a (Downsample) and Figure 4b (Upsample):

  Downsample (Fig 2a):
    maxpool(2x2,stride=2)  ----+
                               +--> add -> 1x1 conv (inverted bottleneck lite)
    DWConv 3x3 stride=2      ----+
                               |
                          1x1 expand (×r) -> ReLU -> 1x1 project
    (the second 1x1 happens on the fused feature; the whole thing
     functions as a stride-2 inverted bottleneck with max-pool residual)

  Upsample (Fig 4b):
    ConvTranspose2d DW 2x2 stride=2 --+
                                      +--> add -> 1x1 conv (fuse)
    Bilinear(×2) + 1x1 conv          --+
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Stem(nn.Module):
    """1x1 conv + BN + ReLU; expands input channels to base channels.

    Per paper Section 3.1: 'contains only a 1x1 convolution, a batch
    normalization and a rectified linear unit activation function'.
    """

    def __init__(self, in_ch: int, out_ch: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    """Two 3x3 convs + BN + ReLU.

    Used for the multi-receptive-field fusion in Eq.(4) and elsewhere.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Downsample(nn.Module):
    """Stride-2 downsample block (paper Figure 2a).

    Combines max-pooling and a 3x3 DW convolution. An inverted-bottleneck
    affine (1x1 expand -> ReLU -> 1x1 project) is applied on the DW
    branch, then both branches are added and fused with a 1x1 conv.

    Spatial downsample factor is 2.
    """

    def __init__(self, in_ch: int, out_ch: int, expand_ratio: int = 2):
        super().__init__()
        # maxpool branch: keeps channels, then 1x1 to out_ch.
        self.maxpool = nn.MaxPool2d(2)
        self.mp_proj = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.mp_bn = nn.BatchNorm2d(out_ch)

        # DW branch: 3x3 stride=2 DW, then inverted bottleneck (expand->project).
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1,
                            groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        hidden = out_ch * expand_ratio
        self.expand = nn.Conv2d(in_ch, hidden, 1, bias=False)
        self.expand_bn = nn.BatchNorm2d(hidden)
        self.act = nn.ReLU(inplace=True)
        self.project = nn.Conv2d(hidden, out_ch, 1, bias=False)

        # Final fusion 1x1 conv.
        self.fuse = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(out_ch)
        self.fuse_act = nn.ReLU(inplace=True)

    def forward(self, x):
        a = self.mp_bn(self.mp_proj(self.maxpool(x)))
        b = self.dw(x)
        b = self.expand_bn(self.expand(self.act(self.dw_bn(b))))
        b = self.project(b)
        out = self.fuse_act(self.fuse_bn(self.fuse(a + b)))
        return out


class Upsample(nn.Module):
    """Stride-2 upsample block (paper Figure 4b).

    Combines a transposed DW convolution with a bilinear-interp + 1x1
    branch. The two branches are added and fused with a 1x1 conv.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # transposed DW branch
        self.dw_up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2,
                                        groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.dw_pw_bn = nn.BatchNorm2d(out_ch)
        # bilinear branch
        self.bil = nn.Upsample(scale_factor=2, mode="bilinear",
                               align_corners=False)
        self.bil_conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bil_bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        # fusion
        self.fuse = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(out_ch)
        self.fuse_act = nn.ReLU(inplace=True)

    def forward(self, x):
        a = self.dw_pw_bn(self.dw_pw(self.act(self.dw_bn(self.dw_up(x)))))
        b = self.bil_bn(self.bil_conv(self.bil(x)))
        out = self.fuse_act(self.fuse_bn(self.fuse(a + b)))
        return out
