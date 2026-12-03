from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("smooth_logits_f32")


def accepts(logits: Tensor, kernel: Tensor, mask: Optional[Tensor] = None, den: Optional[Tensor] = None) -> Accept:
    if logits.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{logits.dtype}: the kernel computes in float32 or float64")
    if not kernel.is_floating_point():
        return Accept.none("a kernel of a non-float dtype")
    if mask is not None:
        if mask.dtype != torch.bool:
            return Accept.none(f"a {mask.dtype} mask: the kernel takes a bool mask")
        if den is not None and not den.is_floating_point():
            return Accept.none("a denominator of a non-float dtype")
    used = [t for t in (logits, kernel, mask, den if mask is not None else None) if t is not None]
    if any(t.requires_grad for t in used):
        return Accept.none("an input needs gradients")
    if any(t.device.type != "cpu" for t in used):
        return Accept.none("inputs on different devices")
    return Accept.all()


def run(logits: Tensor, kernel: Tensor, mask: Optional[Tensor] = None, den: Optional[Tensor] = None) -> Out:
    import probixi_native

    from .reference import check, taps

    check(logits, kernel, mask, den)
    shape = logits.shape
    x = logits.reshape(1, *shape) if logits.ndim == 2 else logits
    if x.numel() == 0:
        return Out(torch.empty_like(logits))
    fn = probixi_native.smooth_logits_f32 if logits.dtype == torch.float32 else probixi_native.smooth_logits_f64
    masked = mask is not None
    out = fn(
        x.contiguous().numpy(),
        taps(kernel, logits).contiguous().numpy(),
        mask.contiguous().numpy() if masked else None,
        den.to(logits.dtype).contiguous().numpy() if masked else None,
        threads(),
    )
    return Out(torch.from_numpy(out).reshape(shape))
