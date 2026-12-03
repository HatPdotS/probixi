from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ...peakfinding.peaks.neighborhood import _separable_1d
from . import Out


def check(logits: Tensor, kernel: Tensor, mask: Optional[Tensor], den: Optional[Tensor]) -> None:
    """Raise ValueError unless the shapes fit the step (host metadata only)."""
    if logits.ndim not in (2, 3):
        raise ValueError(f"logits must be (H, W) or (B, H, W), not {tuple(logits.shape)}")
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 != 1:
        raise ValueError(f"kernel must be (k, k) with k odd, not {tuple(kernel.shape)}")
    if mask is None:
        return
    hw = tuple(logits.shape[-2:])
    if den is None:
        raise ValueError("den is required with a mask (mask_denominator(mask, kernel) gives it)")
    if tuple(mask.shape) != hw or tuple(den.shape) != hw:
        raise ValueError(f"mask {tuple(mask.shape)} and den {tuple(den.shape)} must be {hw}")


def taps(kernel: Tensor, like: Tensor) -> Tensor:
    """The 1-D factor ``a`` of ``kernel = outer(a, a)``, in the dtype and on the
    device of ``like``: what every backend correlates with."""
    return _separable_1d(kernel).to(like)


def reflect(i: Tensor, n: int) -> Tensor:
    """Indices ``i`` reflected into ``0..n-1`` without repeating the edge
    (-1 -> 1, n -> n - 2), repeatedly for indices further out; n = 1 maps
    everything to 0."""
    period = max(2 * n - 2, 1)
    j = torch.remainder(i, period)
    return torch.where(j < n, j, period - j)


def correlate(x: Tensor, a: Tensor, dim: int) -> Tensor:
    """Reflect-padded correlation of ``x`` with the taps ``a`` along ``dim``
    (-2: down the rows, -1: along the columns), ``k`` shifted multiply-adds in
    the dtype of ``x``, the taps in order. Not a convolution library's: cuDNN
    may round float32 to TF32, and the result would depend on a global flag."""
    k = a.numel()
    p = k // 2
    n = x.shape[dim]
    xp = x.index_select(dim, reflect(torch.arange(-p, n + p, device=x.device), n))
    out = xp.narrow(dim, 0, n) * a[0]
    for d in range(1, k):
        out.addcmul_(xp.narrow(dim, d, n), a[d])
    return out


def smooth_logits(
    logits: Tensor,
    kernel: Tensor,
    mask: Optional[Tensor] = None,
    den: Optional[Tensor] = None,
) -> Out:
    check(logits, kernel, mask, den)
    if logits.numel() == 0:
        return Out(torch.empty_like(logits))
    a = taps(kernel, logits)
    x = logits if mask is None else logits * mask.to(logits)
    # rows then columns: the window's sum of outer(a, a) m logits
    num = correlate(correlate(x, a, -2), a, -1)
    if mask is None:
        return Out(num)
    return Out(num / den.to(logits))
