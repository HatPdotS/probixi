from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, constants, refusal

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("filter_blobs_f32") or has("filter_blobs_f64")


def accepts(
    size: Tensor,
    eccentricity: Tensor,
    peakedness: Tensor,
    response_max: Optional[Tensor],
    params: Params,
) -> Accept:
    why = refusal(size, eccentricity, peakedness, response_max)
    return Accept.none(why) if why else Accept.all()


def _flat(t: Tensor, dtype=None):
    return t.reshape(-1).to(dtype or t.dtype).contiguous().numpy()


def run(
    size: Tensor,
    eccentricity: Tensor,
    peakedness: Tensor,
    response_max: Optional[Tensor],
    params: Params,
) -> Out:
    import probixi_native

    k = constants(params, response_max is not None)
    fn = probixi_native.filter_blobs_f64 if eccentricity.dtype == torch.float64 else probixi_native.filter_blobs_f32
    keep, cap = fn(
        _flat(size, torch.int64),
        _flat(eccentricity),
        _flat(peakedness),
        _flat(response_max) if k.footprint else None,
        k.footprint,
        k.size_lo,
        k.size_hi,
        k.eccentricity_max,
        k.peakedness_min,
        k.threshold,
        k.footprint_c,
        threads(),
    )
    shape = size.shape
    return Out(torch.from_numpy(keep).reshape(shape), torch.from_numpy(cap).reshape(shape))
