from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("project_f32")


def accepts(q: Tensor, bases: Tensor, consts: Tensor) -> Accept:
    if q.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{q.dtype}: the kernel computes in float32 or float64")
    if bases.dtype != q.dtype or consts.dtype != q.dtype:
        return Accept.none("q, bases and constants of different dtypes")
    if q.requires_grad:
        return Accept.none("q needs gradients")
    return Accept.all()


def run(q: Tensor, bases: Tensor, consts: Tensor) -> Out:
    import probixi_native

    fn = probixi_native.project_f32 if q.dtype == torch.float32 else probixi_native.project_f64
    xy = fn(q.contiguous().numpy(), bases.contiguous().numpy(), consts.contiguous().numpy(), threads())
    return Out(torch.from_numpy(xy))
