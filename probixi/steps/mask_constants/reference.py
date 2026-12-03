"""The torch reference of mask_constants, and the helpers every backend shares.

Correlations are shifted multiply-adds in the output dtype, in the order of
the kernel's taps (row-major), not cuDNN convolutions: those round float32 to
TF32 for large inputs, so the result would depend on the device and on a
global flag. Box sums are separable shifted adds (rows, then columns), exact
for a bool mask.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from . import COUNT_FLOOR, SMOOTH_FLOOR, Out, Params

_DTYPES = ("float16", "bfloat16", "float32", "float64")


def out_dtype(params: Params) -> torch.dtype:
    """The torch dtype of the outputs."""
    return getattr(torch, params.dtype)


def check(mask: Tensor, smooth_kernel: Optional[Tensor], mf_kernels: Sequence[Tensor], params: Params) -> None:
    """Raise ValueError unless the arguments fit the step (host metadata only)."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be (H, W), not {tuple(mask.shape)}")
    if mask.is_complex():
        raise ValueError("mask must be bool or real")
    if params.dtype not in _DTYPES:
        raise ValueError(f"params.dtype must be one of {', '.join(_DTYPES)}, not {params.dtype!r}")
    if params.annulus is not None and len(params.annulus) != 2:
        raise ValueError(f"params.annulus must be (inner, outer) or None, not {params.annulus!r}")
    kernels = ([smooth_kernel] if smooth_kernel is not None else []) + list(mf_kernels)
    for k in kernels:
        if k.ndim != 2:
            raise ValueError("kernel must be 2D")
        if k.shape[0] % 2 != 1 or k.shape[1] % 2 != 1:
            raise ValueError(f"kernel must have odd sizes, not {tuple(k.shape)}")
        if k.is_complex():
            raise ValueError("kernel must be real")
        if k.device != mask.device:
            raise ValueError(f"kernel on {k.device}, mask on {mask.device}")


def smooth_weights(kernel: Tensor, dtype: torch.dtype) -> Tensor:
    """The smoothing kernel in the output dtype: what ``smooth_den`` correlates with."""
    return kernel.to(dtype)


def mf_weights(kernel: Tensor, dtype: torch.dtype) -> Tensor:
    """``u²`` with ``u = K / max(||K||, 1e-12)`` in the output dtype: what each
    ``mf_den`` correlates with."""
    k = kernel.to(dtype)
    u = k / k.norm().clamp_min(1e-12)
    return u * u


def annulus_weights(inner: int, outer: int, dtype: torch.dtype, device) -> Tensor:
    """The box annulus as one kernel: 1 where ``|offset|_inf <= outer`` minus 1
    where ``|offset|_inf <= inner`` (no hole for inner < 1, the pixel alone for
    outer < 1), so that ``count = max(Σ w·m, 1)``. Integer weights: exact for
    a bool mask in any order of summation."""
    o = max(int(outer), 0)
    i = int(inner) if inner >= 1 else 0
    R = max(o, i)
    ax = torch.arange(-R, R + 1, device=device).abs()
    cheb = torch.maximum(ax[:, None], ax[None, :])
    w = (cheb <= o).to(dtype)
    if inner >= 1:
        w = w - (cheb <= i).to(dtype)
    return w


def reflect_index(n: int, pad: int, device) -> Tensor:
    """Source index of each of ``n + 2 pad`` positions, reflected at both ends
    without repeating the edge (torch's ``reflect``); positions further out
    than ``n - 1`` reflect again, and a single row or column repeats."""
    i = torch.arange(-pad, n + pad, device=device)
    if n == 1:
        return torch.zeros_like(i)
    period = 2 * (n - 1)
    j = i.remainder(period)
    return torch.where(j >= n, period - j, j)


def correlate(padded: Tensor, w: Tensor, H: int, W: int) -> Tensor:
    """``out[i, j] = Σ_ab w[a, b] · padded[i + a, j + b]`` over the taps in
    row-major order, as shifted multiply-adds in the dtype of ``w``."""
    out = torch.zeros((H, W), dtype=w.dtype, device=padded.device)
    kh, kw = w.shape
    for a in range(kh):
        for b in range(kw):
            out.addcmul_(padded[a : a + H, b : b + W], w[a, b])
    return out


def box_sum(m: Tensor, r: int) -> Tensor:
    """The (2r + 1)² box sum of ``m``, zero outside; the pixel itself for r < 1."""
    if r < 1:
        return m.clone()
    H, W = m.shape
    p = F.pad(m, (0, 0, r, r))
    t = p[0:H].clone()
    for d in range(1, 2 * r + 1):
        t += p[d : d + H]
    p = F.pad(t, (r, r, 0, 0))
    out = p[:, 0:W].clone()
    for d in range(1, 2 * r + 1):
        out += p[:, d : d + W]
    return out


def mask_constants(
    mask: Tensor,
    smooth_kernel: Optional[Tensor],
    mf_kernels: Sequence[Tensor] = (),
    params: Params = Params(),
) -> Out:
    check(mask, smooth_kernel, mf_kernels, params)
    dtype = out_dtype(params)
    H, W = mask.shape
    m = mask.to(dtype)

    if m.numel() == 0:  # no pixel, nothing to pad
        return Out(
            m.new_empty((H, W)) if params.annulus is not None else None,
            m.new_empty((H, W)) if smooth_kernel is not None else None,
            m.new_empty((len(mf_kernels), H, W)),
        )

    count = None
    if params.annulus is not None:
        inner, outer = (int(r) for r in params.annulus)
        c = box_sum(m, outer)
        if inner >= 1:
            c = c - box_sum(m, inner)
        count = c.clamp_min(COUNT_FLOOR)

    smooth = None
    if smooth_kernel is not None:
        k = smooth_weights(smooth_kernel, dtype)
        rows = reflect_index(H, k.shape[0] // 2, m.device)
        cols = reflect_index(W, k.shape[1] // 2, m.device)
        padded = m.index_select(0, rows).index_select(1, cols)
        smooth = correlate(padded, k, H, W).clamp_min(SMOOTH_FLOOR)

    dens = []
    for kernel in mf_kernels:
        w = mf_weights(kernel, dtype)
        ph, pw = w.shape[0] // 2, w.shape[1] // 2
        dens.append(correlate(F.pad(m, (pw, pw, ph, ph)), w, H, W))
    mf_den = torch.stack(dens) if dens else m.new_empty((0, H, W))
    return Out(count, smooth, mf_den)
