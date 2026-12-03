from __future__ import annotations

from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, check, refusal

DEVICE = "cuda"


def accepts(order: Tensor, n_eligible: Tensor, params: Params) -> Accept:
    why = refusal(order, n_eligible)
    return Accept.none(why) if why else Accept.all()


def run(order: Tensor, n_eligible: Tensor, params: Params) -> Out:
    from ...kernels.candidates import take

    check(order, n_eligible, params)
    return Out(*take(order, n_eligible, params.start, params.count))
