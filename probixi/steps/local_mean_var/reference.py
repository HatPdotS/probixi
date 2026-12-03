from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from . import Out, Params


def check(residual: Tensor, mask: Tensor, count: Optional[Tensor], clip_hi: Optional[Tensor]) -> None:
    """Raise ValueError unless the shapes and devices fit the step (host metadata only)."""
    if residual.ndim not in (2, 3):
        raise ValueError(f"residual must be (H, W) or (B, H, W), not {tuple(residual.shape)}")
    hw = tuple(residual.shape[-2:])
    if tuple(mask.shape) != hw:
        raise ValueError(f"mask {tuple(mask.shape)} must be {hw}")
    if count is not None and tuple(count.shape) != hw:
        raise ValueError(f"count {tuple(count.shape)} must be {hw}")
    if clip_hi is not None:
        try:
            fits = torch.broadcast_shapes(clip_hi.shape, residual.shape) == residual.shape
        except RuntimeError:
            fits = False
        if not fits:
            raise ValueError(f"clip_hi {tuple(clip_hi.shape)} does not broadcast to {tuple(residual.shape)}")
    for name, t in (("mask", mask), ("count", count), ("clip_hi", clip_hi)):
        if t is not None and t.device != residual.device:
            raise ValueError(f"{name} is on {t.device}, the residual on {residual.device}")


def _box(x: Tensor, radius: int) -> Tensor:
    # zero-padded (2r+1)^2 box sums over the last two dims: the 2r+1 shifted rows added in
    # order of offset, then the 2r+1 shifted columns. Not conv2d: cuDNN may round its
    # inputs to TF32 (a global flag), 1e-3 off in float32
    if radius < 1:
        return x
    H, W = x.shape[-2:]
    k = 2 * radius + 1
    p = F.pad(x, (0, 0, radius, radius))
    t = p[..., 0:H, :].clone()
    for d in range(1, k):
        t += p[..., d : d + H, :]
    p = F.pad(t, (radius, radius))
    s = p[..., 0:W].clone()
    for d in range(1, k):
        s += p[..., d : d + W]
    return s


def local_mean_var(
    residual: Tensor,
    mask: Tensor,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
    params: Params = Params(),
) -> Out:
    check(residual, mask, count, clip_hi)
    if residual.numel() == 0:
        return Out(torch.empty_like(residual), torch.empty_like(residual))
    m = mask.to(residual.dtype)
    r = residual if clip_hi is None else torch.minimum(residual, clip_hi.to(residual.dtype))
    rm = r * m
    moments = torch.stack((rm, r * rm))  # sums of r m and r^2 m
    sums = _box(moments, params.outer)
    if params.inner >= 1:
        sums = sums - _box(moments, params.inner)
    if count is None:
        count = _box(m, params.outer)
        if params.inner >= 1:
            count = count - _box(m, params.inner)
        count = count.clamp_min(1.0)
    count = count.to(residual.dtype)
    mean = sums[0] / count
    ex2 = sums[1] / count
    return Out(mean, (ex2 - mean * mean).clamp_min(0.0))
