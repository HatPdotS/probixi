from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, check, refusal

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("candidates_take")


def accepts(order: Tensor, n_eligible: Tensor, params: Params) -> Accept:
    why = refusal(order, n_eligible)
    return Accept.none(why) if why else Accept.all()


def run(order: Tensor, n_eligible: Tensor, params: Params) -> Out:
    import probixi_native

    check(order, n_eligible, params)
    index, real = probixi_native.candidates_take(
        order.contiguous().numpy(),
        n_eligible.contiguous().numpy(),
        int(params.start),
        int(params.count),
        threads(),
    )
    return Out(torch.from_numpy(index), torch.from_numpy(real))
