from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out

DEVICE = "cuda"


def accepts(q: Tensor, bases: Tensor, consts: Tensor) -> Accept:
    if q.dtype != torch.float32:
        return Accept.none(f"{q.dtype}: the kernel computes in float32")
    if bases.dtype != q.dtype or consts.dtype != q.dtype:
        return Accept.none("q, bases and constants of different dtypes")
    if q.requires_grad:
        return Accept.none("q needs gradients")
    if q.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    return Accept.all()


def run(q: Tensor, bases: Tensor, consts: Tensor) -> Out:
    from ...kernels.forward import project

    if q.shape[0] == 0:
        return Out(q.new_empty((0, 2)))
    return Out(project(q, bases.contiguous() if bases.shape[0] else None, consts.contiguous()))
