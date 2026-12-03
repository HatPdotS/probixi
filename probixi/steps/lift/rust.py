from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("lift_f32")


def accepts(pos: Tensor, bases: Tensor, consts: Tensor) -> Accept:
    if pos.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{pos.dtype}: the kernel computes in float32 or float64")
    if bases.dtype != pos.dtype or consts.dtype != pos.dtype:
        return Accept.none("positions, bases and constants of different dtypes")
    if pos.requires_grad:
        return Accept.none("the positions need gradients")
    return Accept.all()


def run(pos: Tensor, bases: Tensor, consts: Tensor) -> Out:
    import probixi_native

    fn = probixi_native.lift_f32 if pos.dtype == torch.float32 else probixi_native.lift_f64
    q = fn(pos.contiguous().numpy(), bases.contiguous().numpy(), consts.contiguous().numpy(), threads())
    return Out(torch.from_numpy(q))
