from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out

DEVICE = "cuda"


def accepts(pos: Tensor, bases: Tensor, consts: Tensor) -> Accept:
    if pos.dtype != torch.float32:
        return Accept.none(f"{pos.dtype}: the kernel computes in float32")
    if pos.requires_grad:
        return Accept.none("the positions need gradients")
    if pos.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    return Accept.all()


def run(pos: Tensor, bases: Tensor, consts: Tensor) -> Out:
    from ...kernels.forward import lift

    if pos.shape[0] == 0:
        return Out(pos.new_empty((0, 3)))
    return Out(lift(pos, bases if bases.shape[0] else None, consts))
