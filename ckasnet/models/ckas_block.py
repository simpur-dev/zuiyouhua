"""CKAS (Convolutional Kernel Association Strategy) block and its
ablation variants.

Implements paper Section 3.2 (Eqs. 1-4) faithfully:

  Training (full CKAS):
    3x3 DW -> extract W3 (C,3,3) -> bilinear upsample to W7 (C,7,7)
    -> alpha_q/k/v  (C,7,7), Kaiming-init
    -> W7_q = W7 + alpha_q, W7_k = W7 + alpha_k, W7_v = W7 + alpha_v
    -> per-channel spatial self-attention over the 49 spatial positions:
         attn = softmax( W7_q @ W7_k^T / sqrt(in_c) )     shape (C,49,49)
         W7' = attn @ W7_v                                 shape (C,49) -> (C,7,7)
    -> residual: W7_final = softmax_norm(W7 + W7')  per-channel (Eq.3, typo fixed)
    -> 7x7 DW with the attended W7_final
    -> Concat(f3, f7) -> double_conv -> output

  Inference (paper Section 3.5):
    The CKAS module is dropped. A trained 7x7 DW conv (initialised with
    W7_final computed once from the trained alphas) is used directly.
    `CKASBlock.export_inference_conv()` materialises this conv.

Four variants per Table 1 of the paper are exposed:
  K3                 - single 3x3 DW
  K3_and_K7          - 3x3 + 7x7 DW trained independently
  K3_Bilinear_K7     - 3x3 DW, kernel bilinearly upsampled to 7x7
  K3_CKAS_K7         - full CKAS (attention-recalibrated 7x7 from 3x3)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def bilinear_upsample_kernel(w3: torch.Tensor, out_size: int = 7) -> torch.Tensor:
    """Bilinearly upsample a (C,3,3) DW kernel to (C,out_size,out_size).

    Treats each channel of the kernel as an independent 2D map.
    """
    c = w3.shape[0]
    w = w3.view(c, 1, 3, 3)
    w = F.interpolate(w, size=(out_size, out_size), mode="bilinear",
                      align_corners=False)
    return w.view(c, out_size, out_size)


def per_channel_softmax_normalise(w: torch.Tensor) -> torch.Tensor:
    """Apply softmax over the 49 spatial positions of every channel.

    This matches Eq.(3)'s "normalisation operation is performed on the
    convolution kernel for each channel dimension" - i.e. a probability
    distribution over spatial positions, independently for each channel.
    """
    c = w.shape[0]
    return F.softmax(w.view(c, -1), dim=1).view_as(w)


# ---------------------------------------------------------------------------
# Ablation blocks
# ---------------------------------------------------------------------------
def _double_conv_2c_to_c(channels: int) -> nn.Sequential:
    """Lightweight fusion: 1x1 conv (2C->C) + 3x3 conv (C->C).

    This stands in for the paper's "double_conv" inside Eq.(4). The
    1x1 first halves the channel count from the Concat, the second 3x3
    operates at the block's working width.
    """
    return nn.Sequential(
        nn.Conv2d(channels * 2, channels, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


def _double_conv_c_to_c(channels: int) -> nn.Sequential:
    """Single 3x3 conv + BN + ReLU (used when there's no Concat, e.g. K3)."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


class K3Block(nn.Module):
    """Ablation 1: single 3x3 DW convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1,
                             groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.fuse = _double_conv_c_to_c(channels)

    def forward(self, x):
        f3 = self.act(self.bn3(self.dw3(x)))
        return self.fuse(f3)


class K3K7ParallelBlock(nn.Module):
    """Ablation 2: 3x3 and 7x7 DW convs trained independently."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1,
                             groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3,
                             groups=channels, bias=False)
        self.bn7 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.fuse = _double_conv_2c_to_c(channels)

    def forward(self, x):
        f3 = self.act(self.bn3(self.dw3(x)))
        f7 = self.act(self.bn7(self.dw7(x)))
        return self.fuse(torch.cat([f3, f7], dim=1))


class K3BilinearK7Block(nn.Module):
    """Ablation 3: 3x3 DW, kernel bilinearly upsampled to 7x7 (no attention)."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1,
                             groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.bn7 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.fuse = _double_conv_2c_to_c(channels)

    def forward(self, x):
        f3 = self.act(self.bn3(self.dw3(x)))
        with torch.no_grad():
            w3 = self.dw3.weight.detach().squeeze(1)  # (C,3,3)
            w7 = bilinear_upsample_kernel(w3, 7).unsqueeze(1)  # (C,1,7,7)
        f7 = F.conv2d(x, w7, bias=None, stride=1, padding=3, groups=x.shape[1])
        f7 = self.act(self.bn7(f7))
        return self.fuse(torch.cat([f3, f7], dim=1))


class CKASBlock(nn.Module):
    """Full CKAS block (paper Section 3.2, Eqs. 1-4).

    Training forward produces the optimised 7x7 kernel on-the-fly via
    per-channel spatial self-attention. Inference forward (paper 3.5) is
    *equivalent* because the optimised kernel is constant w.r.t. the input;
    `export_inference_conv()` materialises it as a stock `nn.Conv2d`.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        # 3x3 DW conv (paper Eq.1 input)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1,
                             groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

        # Three trainable matrices alpha_q/k/v, same shape as W7.
        # Eq.(2) of the paper: Kaiming init on a 7x7 conv kernel.
        self.alpha_q = nn.Parameter(torch.empty(channels, 7, 7))
        self.alpha_k = nn.Parameter(torch.empty(channels, 7, 7))
        self.alpha_v = nn.Parameter(torch.empty(channels, 7, 7))
        nn.init.kaiming_normal_(self.alpha_q, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.alpha_k, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.alpha_v, mode="fan_out", nonlinearity="relu")

        self.bn7 = nn.BatchNorm2d(channels)

        # Multi-receptive-field fusion (Eq.4): Concat then "double_conv"
        # — the paper says "two convolution operations". We use a 1x1
        # projection (2C -> C) followed by a 3x3 conv (C -> C), which
        # keeps the parameter count close to the paper's 14.7 M budget
        # while honouring the "two ops" description.
        self.fuse_proj = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.fuse_bn = nn.BatchNorm2d(channels)
        self.fuse_act = nn.ReLU(inplace=True)
        self.fuse_conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.fuse_conv_bn = nn.BatchNorm2d(channels)
        self.fuse_conv_act = nn.ReLU(inplace=True)

        # Cache for inference export (set after training or by export method).
        self._cached_w7: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Eq.(1): per-channel spatial self-attention over the kernel
    # ------------------------------------------------------------------
    def _attended_kernel(self, w7: torch.Tensor) -> torch.Tensor:
        """Apply Eq.(1) to a (C,7,7) base kernel.

        Returns the residual + softmax-normalised kernel of shape (C,7,7).
        """
        C = self.channels
        scale = float(C) ** 0.5

        Wq = (w7 + self.alpha_q).view(C, 49)
        Wk = (w7 + self.alpha_k).view(C, 49)
        Wv = (w7 + self.alpha_v).view(C, 49)

        # Per-channel self-attention over the 49 spatial positions.
        # Q: (C,49,1), K: (C,49,1) -> scores (C,49,49); softmax over keys.
        Q = Wq.unsqueeze(2)
        K = Wk.unsqueeze(2)
        scores = torch.bmm(Q, K.transpose(1, 2)) / scale             # (C,49,49)
        attn = scores.softmax(dim=-1)
        # attn @ V: (C,49,49) @ (C,49,1) -> (C,49,1) -> (C,49)
        out = torch.bmm(attn, Wv.unsqueeze(2)).squeeze(-1)
        W7_prime = out.view(C, 7, 7)

        # Eq.(3) residual + per-channel softmax normalisation.
        # The paper formula has the typo "(W7' + W7')"; the surrounding
        # text explicitly defines the residual against the base kernel W7.
        W_final = per_channel_softmax_normalise(w7 + W7_prime)
        return W_final

    def _current_kernel(self) -> torch.Tensor:
        """Compose the live 7x7 kernel: bilinear(W3) -> Eq.(1) -> Eq.(3)."""
        w3 = self.dw3.weight.detach().squeeze(1)            # (C,3,3)
        w7 = bilinear_upsample_kernel(w3, 7)                # (C,7,7)
        return self._attended_kernel(w7)                     # (C,7,7)

    def forward(self, x):
        # 3x3 DW feature
        f3 = self.act(self.bn3(self.dw3(x)))

        # 7x7 DW feature with attention-recalibrated kernel.
        # Detach the kernel so gradients flow only through alpha_q/k/v
        # and the 3x3 conv, matching the paper's description of the
        # training-time data flow.
        with torch.no_grad():
            w7 = bilinear_upsample_kernel(
                self.dw3.weight.detach().squeeze(1), 7)
        w7_final = self._attended_kernel(w7)
        w7_for_conv = w7_final.unsqueeze(1)                 # (C,1,7,7)

        f7 = F.conv2d(x, w7_for_conv, bias=None, stride=1,
                      padding=3, groups=x.shape[1])
        f7 = self.act(self.bn7(f7))

        fused = self.fuse_act(self.fuse_bn(self.fuse_proj(
            torch.cat([f3, f7], dim=1))))
        return self.fuse_conv_act(self.fuse_conv_bn(self.fuse_conv(fused)))

    # ------------------------------------------------------------------
    # Inference: drop the CKAS path, use a fixed 7x7 DW conv
    # ------------------------------------------------------------------
    @torch.no_grad()
    def export_inference_conv(self) -> nn.Conv2d:
        """Materialise the trained 7x7 kernel as a stock Conv2d.

        Per Section 3.5 of the paper, at inference the CKAS module is
        removed and the optimised 7x7 weights are loaded directly into a
        7x7 DW conv. This returns such a conv (in eval mode, with running
        BN statistics captured at training time).
        """
        w7_final = self._current_kernel().unsqueeze(1)       # (C,1,7,7)
        conv = nn.Conv2d(self.channels, self.channels, 7,
                         padding=3, groups=self.channels, bias=False)
        conv.weight.data.copy_(w7_final)
        return conv

    @torch.no_grad()
    def export_inference_block(self) -> "InferenceCKASBlock":
        """Return an inference-only block: 3x3 DW + 7x7 DW + Concat + fuse."""
        conv7 = self.export_inference_conv()
        return InferenceCKASBlock(self.dw3, self.bn3, conv7, self.bn7,
                                  self.act,
                                  self.fuse_proj, self.fuse_bn, self.fuse_act,
                                  self.fuse_conv, self.fuse_conv_bn,
                                  self.fuse_conv_act)


class InferenceCKASBlock(nn.Module):
    """Inference-only CKAS block: 3x3 DW + fixed 7x7 DW + Concat + fuse."""

    def __init__(self, dw3: nn.Conv2d, bn3: nn.BatchNorm2d,
                 dw7: nn.Conv2d, bn7: nn.BatchNorm2d,
                 act: nn.Module,
                 fuse_proj: nn.Conv2d, fuse_bn: nn.BatchNorm2d,
                 fuse_act: nn.Module,
                 fuse_conv: nn.Conv2d, fuse_conv_bn: nn.BatchNorm2d,
                 fuse_conv_act: nn.Module):
        super().__init__()
        self.dw3 = dw3
        self.bn3 = bn3
        self.dw7 = dw7
        self.bn7 = bn7
        self.act = act
        self.fuse_proj = fuse_proj
        self.fuse_bn = fuse_bn
        self.fuse_act = fuse_act
        self.fuse_conv = fuse_conv
        self.fuse_conv_bn = fuse_conv_bn
        self.fuse_conv_act = fuse_conv_act

    def forward(self, x):
        f3 = self.act(self.bn3(self.dw3(x)))
        f7 = self.act(self.bn7(self.dw7(x)))
        fused = self.fuse_act(self.fuse_bn(self.fuse_proj(
            torch.cat([f3, f7], dim=1))))
        return self.fuse_conv_act(self.fuse_conv_bn(self.fuse_conv(fused)))


# ---------------------------------------------------------------------------
# Shared DoubleConv used by Eq.(4) (Concat -> two 3x3 convs)
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """Two 3x3 convs + BN + ReLU, matching Eq.(4)'s 'double_conv'."""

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


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
BLOCK_REGISTRY = {
    "K3": K3Block,
    "K3_and_K7": K3K7ParallelBlock,
    "K3_Bilinear_K7": K3BilinearK7Block,
    "K3_CKAS_K7": CKASBlock,
}


def build_block(name: str, channels: int) -> nn.Module:
    if name not in BLOCK_REGISTRY:
        raise ValueError(
            f"Unknown block variant: {name}. Choose from {list(BLOCK_REGISTRY)}"
        )
    return BLOCK_REGISTRY[name](channels)
