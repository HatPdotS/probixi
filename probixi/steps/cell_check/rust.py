from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, constants

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("cell_check_f32")


def accepts(A: Tensor, params: Params) -> Accept:
    if A.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{A.dtype}: the kernel computes in float32 or float64")
    if A.requires_grad:
        return Accept.none("A needs gradients")
    return Accept.all()


def run(A: Tensor, params: Params) -> Out:
    import probixi_native

    fn = probixi_native.cell_check_f32 if A.dtype == torch.float32 else probixi_native.cell_check_f64
    k = np.array(constants(params), dtype=np.float64)
    out = fn(A.contiguous().numpy(), k, threads())
    return Out(*(torch.from_numpy(x) for x in out))
