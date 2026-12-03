from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from . import ALL, BRIGHTEST, NEAREST, Out, Params, branch, keep_all, refusal

DEVICE = "cuda"


def accepts(q: Tensor, intensities: Optional[Tensor], params: Params) -> Accept:
    why = refusal(q, intensities, params, "cuda")
    if why:
        return Accept.none(why)
    b = branch(q, intensities, params)
    values = intensities if b == BRIGHTEST else q
    if b != ALL and values.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    return Accept.all()


def run(q: Tensor, intensities: Optional[Tensor], params: Params) -> Out:
    b = branch(q, intensities, params)
    if b == ALL:
        return keep_all(q)
    from ...kernels.select_seed_peaks import select

    values = (intensities if b == BRIGHTEST else q).detach().contiguous()
    index = select(values, params.cap, nearest=b == NEAREST)
    return Out(index, torch.ones((), dtype=torch.bool, device=index.device))
