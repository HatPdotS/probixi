from __future__ import annotations

from typing import Optional

from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, constants, refusal

DEVICE = "cuda"


def accepts(
    size: Tensor,
    eccentricity: Tensor,
    peakedness: Tensor,
    response_max: Optional[Tensor],
    params: Params,
) -> Accept:
    why = refusal(size, eccentricity, peakedness, response_max)
    return Accept.none(why) if why else Accept.all()


def run(
    size: Tensor,
    eccentricity: Tensor,
    peakedness: Tensor,
    response_max: Optional[Tensor],
    params: Params,
) -> Out:
    from ...kernels.filter_blobs import filter_blobs

    k = constants(params, response_max is not None)
    return Out(*filter_blobs(size, eccentricity, peakedness, response_max, k))
