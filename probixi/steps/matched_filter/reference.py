from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ...peakfinding.peaks.neighborhood import _separable_1d
from . import Out, Params


def check(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor) -> None:
    """Raise ValueError unless the shapes fit the step (host metadata only)."""
    if z.ndim not in (2, 3):
        raise ValueError(f"z must be (H, W) or (B, H, W), not {tuple(z.shape)}")
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 != 1:
        raise ValueError(f"kernel must be (k, k) with k odd, not {tuple(kernel.shape)}")
    hw = tuple(z.shape[-2:])
    if tuple(mask.shape) != hw or tuple(den.shape) != hw:
        raise ValueError(f"mask {tuple(mask.shape)} and den {tuple(den.shape)} must be {hw}")


def taps(kernel: Tensor, like: Tensor) -> Tensor:
    """The 1-D factor ``a`` of ``u = kernel / ||kernel|| = outer(a, a)``, in the
    dtype and on the device of ``like``: what every backend correlates with."""
    u = (kernel / kernel.norm().clamp_min(1e-12)).to(like)
    return _separable_1d(u)


def correlate(x: Tensor, a: Tensor, dim: int) -> Tensor:
    """Zero-padded correlation of ``x`` with the taps ``a`` along ``dim`` (-2:
    down the rows, -1: along the columns): ``k`` shifted multiply-adds in the
    dtype of ``x``. Not a convolution library's: cuDNN rounds float32 to TF32
    for large inputs (on GH200 the 15-tap filter was 14-22 times the tolerance
    off), and the result would then depend on a global flag."""
    k = a.numel()
    p = k // 2
    n = x.shape[dim]
    xp = F.pad(x, (p, p) if dim == -1 else (0, 0, p, p))
    out = xp.narrow(dim, 0, n) * a[0]
    for d in range(1, k):
        out.addcmul_(xp.narrow(dim, d, n), a[d])
    return out


def matched_filter(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Out:
    check(z, kernel, mask, den)
    if z.numel() == 0:
        return Out(torch.empty_like(z))
    a = taps(kernel, z)
    zm = z * mask.to(z)
    # rows then columns, zero-padded: sum over the window of u m z
    num = correlate(correlate(zm, a, -2), a, -1)
    T = num / den.to(z).clamp_min(1e-12).sqrt()
    if params.scale != 1.0:
        T = T / params.scale
    return Out(T)
