from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from . import Out, Params, check, footprint_on


def footprint_cap(response_max: Tensor, scale: float, threshold: float, tolerance: float) -> Tensor:
    # tolerance x 2 pi s^2 ln(R / T), the area where a Gaussian of height R exceeds T
    ratio = (response_max / threshold).clamp_min(1.0)
    return tolerance * 2.0 * math.pi * scale * scale * torch.log(ratio)


def filter_blobs(
    size: Tensor,
    eccentricity: Tensor,
    peakedness: Tensor,
    response_max: Optional[Tensor],
    params: Params,
) -> Out:
    check(params)
    cap_n = torch.full_like(size, params.size_max)
    if footprint_on(params, response_max is not None):
        cap = torch.maximum(
            cap_n.to(response_max.dtype),
            footprint_cap(response_max, params.footprint_scale, params.threshold, params.footprint_tolerance),
        )
        size_ok = size <= cap
    else:
        cap = cap_n.to((response_max if response_max is not None else eccentricity).dtype)
        size_ok = size <= cap_n
    keep = (
        (size >= params.size_min)
        & size_ok
        & (eccentricity <= params.eccentricity_max)
        & (peakedness >= params.peakedness_min)
    )
    return Out(keep, cap)
