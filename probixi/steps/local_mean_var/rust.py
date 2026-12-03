from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, radii

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("local_mean_var_f32")


def accepts(
    residual: Tensor,
    mask: Tensor,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
    params: Params = Params(),
) -> Accept:
    if residual.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{residual.dtype}: the kernel computes in float32 or float64")
    if any(t is not None and t.requires_grad for t in (residual, mask, count, clip_hi)):
        return Accept.none("an input needs gradients")
    return Accept.all()


def run(
    residual: Tensor,
    mask: Tensor,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
    params: Params = Params(),
) -> Out:
    import probixi_native

    from .reference import check

    check(residual, mask, count, clip_hi)
    shape, dtype = residual.shape, residual.dtype
    r3 = residual.reshape(1, *shape) if residual.ndim == 2 else residual
    if r3.numel() == 0:
        return Out(torch.empty_like(residual), torch.empty_like(residual))
    H, W = shape[-2:]
    clip = None
    if clip_hi is not None:
        c = torch.broadcast_to(clip_hi.to(dtype), shape)
        # one clip map for every frame where it broadcasts so, else one per frame
        clip = c.reshape(-1, H, W)[:1] if c.ndim == 2 or c.stride(0) == 0 else c
        clip = clip.contiguous().numpy()
    fn = probixi_native.local_mean_var_f32 if dtype == torch.float32 else probixi_native.local_mean_var_f64
    ro, ri = radii(params)
    mean, var = fn(
        r3.contiguous().numpy(),
        mask.to(dtype).contiguous().numpy(),
        None if count is None else count.to(dtype).contiguous().numpy(),
        clip,
        ro,
        ri,
        threads(),
    )
    return Out(torch.from_numpy(mean).reshape(shape), torch.from_numpy(var).reshape(shape))
