from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("matched_filter_f32")


def accepts(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Accept:
    if z.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{z.dtype}: the kernel computes in float32 or float64")
    if mask.dtype != torch.bool:
        return Accept.none(f"a {mask.dtype} mask: the kernel takes a bool mask")
    if not (kernel.is_floating_point() and den.is_floating_point()):
        return Accept.none("kernel or denominator of a non-float dtype")
    if z.requires_grad or kernel.requires_grad or den.requires_grad:
        return Accept.none("an input needs gradients")
    if any(t.device.type != "cpu" for t in (kernel, mask, den)):
        return Accept.none("inputs on different devices")
    return Accept.all()


def run(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Out:
    import probixi_native

    from .reference import check, taps

    check(z, kernel, mask, den)
    shape = z.shape
    z3 = z.reshape(1, *shape) if z.ndim == 2 else z
    if z3.numel() == 0:
        return Out(torch.empty_like(z))
    fn = probixi_native.matched_filter_f32 if z.dtype == torch.float32 else probixi_native.matched_filter_f64
    T = fn(
        z3.contiguous().numpy(),
        taps(kernel, z).contiguous().numpy(),
        mask.contiguous().numpy(),
        den.to(z.dtype).contiguous().numpy(),
        float(params.scale),
        threads(),
    )
    return Out(torch.from_numpy(T).reshape(shape))
