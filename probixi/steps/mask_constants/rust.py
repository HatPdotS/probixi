from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import SMOOTH_FLOOR, Out, Params

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("mask_correlate_f32")


def accepts(
    mask: Tensor,
    smooth_kernel: Optional[Tensor],
    mf_kernels: Sequence[Tensor] = (),
    params: Params = Params(),
) -> Accept:
    if params.dtype not in ("float32", "float64"):
        return Accept.none(f"{params.dtype}: the kernel computes in float32 or float64")
    if mask.is_complex():
        return Accept.none(f"a {mask.dtype} mask")
    kernels = ([smooth_kernel] if smooth_kernel is not None else []) + list(mf_kernels)
    if any(k.is_complex() for k in kernels):
        return Accept.none("a complex kernel")
    if mask.requires_grad or any(k.requires_grad for k in kernels):
        return Accept.none("an input needs gradients")
    if any(k.device.type != "cpu" for k in kernels):
        return Accept.none("inputs on different devices")
    return Accept.all()


def run(
    mask: Tensor,
    smooth_kernel: Optional[Tensor],
    mf_kernels: Sequence[Tensor] = (),
    params: Params = Params(),
) -> Out:
    import probixi_native

    from .reference import check, mf_weights, out_dtype, smooth_weights

    check(mask, smooth_kernel, mf_kernels, params)
    dtype = out_dtype(params)
    H, W = mask.shape
    suffix = "f32" if dtype == torch.float32 else "f64"
    if mask.dtype == torch.bool:
        m = mask.contiguous().numpy()
    else:  # real weights: as the reference, mask.to(dtype)
        m = mask.to(dtype).contiguous().numpy()
        suffix += "_w"
    correlate = getattr(probixi_native, f"mask_correlate_{suffix}")
    annulus = getattr(probixi_native, f"mask_annulus_{suffix}")
    n = threads()

    count = None
    if params.annulus is not None:
        inner, outer = (int(r) for r in params.annulus)
        count = torch.from_numpy(annulus(m, inner, outer, n))
    smooth = None
    if smooth_kernel is not None:
        w = smooth_weights(smooth_kernel, dtype).contiguous().numpy()
        smooth = torch.from_numpy(correlate(m, w, True, SMOOTH_FLOOR, n))
    mf_den = torch.empty((len(mf_kernels), H, W), dtype=dtype)
    for i, kernel in enumerate(mf_kernels):
        w = mf_weights(kernel, dtype).contiguous().numpy()
        mf_den[i] = torch.from_numpy(correlate(m, w, False, None, n))
    return Out(count, smooth, mf_den)
