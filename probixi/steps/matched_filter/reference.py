from __future__ import annotations

import torch
from torch import Tensor

from ...peakfinding.peaks.neighborhood import _sep_correlate, _separable_1d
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


def matched_filter(z: Tensor, kernel: Tensor, mask: Tensor, den: Tensor, params: Params = Params()) -> Out:
    check(z, kernel, mask, den)
    if z.numel() == 0:
        return Out(torch.empty_like(z))
    a = taps(kernel, z)
    zb = z.reshape(1, 1, *z.shape) if z.ndim == 2 else z.unsqueeze(1)
    zm = zb * mask.to(z).reshape(1, 1, *mask.shape)
    # rows then columns, zero-padded: sum over the window of u m z
    num = _sep_correlate(zm, a, "constant").reshape(z.shape)
    T = num / den.to(z).clamp_min(1e-12).sqrt()
    if params.scale != 1.0:
        T = T / params.scale
    return Out(T)
