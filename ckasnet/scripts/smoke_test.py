"""Quick sanity checks for the CKASnet implementation.

Verifies:
  1. All block variants instantiate and produce correct-shaped outputs.
  2. CKASNet forward returns a list of 5 logits with the expected
     spatial downsample factors (1x, 2x, 4x, 8x, 16x).
  3. Loss decreases after a few optimisation steps on a synthetic batch.
  4. Parameter count for the full CKAS_CKAS_K7 variant.

Run:
    python -m ckasnet.scripts.smoke_test
"""
from __future__ import annotations

import torch

from ckasnet.models import build_ckasnet
from ckasnet.models.losses import DeepSupervisionLoss
from ckasnet.models.ckas_block import build_block
from ckasnet.models.ckasnet import CKASNet


def check_blocks():
    print("=== block variants ===")
    for name in ["K3", "K3_and_K7", "K3_Bilinear_K7", "K3_CKAS_K7"]:
        blk = build_block(name, 32)
        x = torch.randn(2, 32, 64, 64)
        y = blk(x)
        assert y.shape == x.shape, (name, y.shape)
        print(f"  {name:20s} OK  in={tuple(x.shape)} out={tuple(y.shape)}")


def check_forward_and_loss():
    print("=== CKASNet forward ===")
    model = build_ckasnet(num_classes=8, block_variant="K3_CKAS_K7")
    model.eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        outs = model(x)
    assert isinstance(outs, list) and len(outs) == 5, len(outs)
    factors = [1, 2, 4, 8, 16]
    expected_shapes = [(1, 8, 224 // f, 224 // f) for f in factors]
    for o, es, f in zip(outs, expected_shapes, factors):
        assert o.shape == es, (o.shape, es)
        print(f"  classifier factor {f:>2}x  shape={tuple(o.shape)}  OK")


def check_param_count():
    print("=== parameter count ===")
    for variant in ["K3", "K3_and_K7", "K3_Bilinear_K7", "K3_CKAS_K7"]:
        model = build_ckasnet(num_classes=8, block_variant=variant)
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  {variant:20s}  {n/1e6:6.2f} M params")


def check_loss_decreases():
    print("=== loss decreases (synthetic batch) ===")
    torch.manual_seed(0)
    model = build_ckasnet(num_classes=4, block_variant="K3_CKAS_K7").cuda()
    crit = DeepSupervisionLoss(ce_weight=0.3, dice_weight=0.7).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(2, 1, 224, 224, device="cuda")
    y = torch.randint(0, 4, (2, 224, 224), device="cuda")
    losses = []
    for i in range(5):
        opt.zero_grad()
        outs = model(x)
        loss = crit(outs, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"  losses: {[f'{l:.4f}' for l in losses]}")
    assert losses[-1] < losses[0], "loss did not decrease"
    print("  loss decreased ✓")


def check_inference_export():
    print("=== inference model surgery (Section 3.5) ===")
    model = build_ckasnet(num_classes=4, block_variant="K3_CKAS_K7")
    model.eval()
    inf = model.to_inference()
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        y1 = model(x)[0]
        y2 = inf(x)[0]
    diff = (y1 - y2).abs().max().item()
    print(f"  max |train - inference| diff: {diff:.3e}")
    assert diff < 1e-3, f"inference differs too much from training: {diff}"
    n_inf = sum(p.numel() for p in inf.parameters() if p.requires_grad)
    print(f"  inference params: {n_inf/1e6:.2f} M")


if __name__ == "__main__":
    check_blocks()
    check_forward_and_loss()
    check_param_count()
    if torch.cuda.is_available():
        check_loss_decreases()
    else:
        print("(skipping CUDA loss-decrease check, no GPU)")
    check_inference_export()
    print("\nAll checks passed.")
