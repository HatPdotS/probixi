from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, constants
from .reference import _on

DEVICE = "cuda"


def accepts(A: Tensor, params: Params) -> Accept:
    if A.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{A.dtype}: the kernel computes in float32 or float64")
    if A.requires_grad:
        return Accept.none("A needs gradients")
    return Accept.all()


def run(A: Tensor, params: Params) -> Out:
    from ...kernels.cell_check import cell_check

    return Out(*cell_check(A, _on(constants(params), A.device)))
