from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, check, refusal

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("candidates_first_pass")


def accepts(passed: Tensor) -> Accept:
    why = refusal(passed)
    return Accept.none(why) if why else Accept.all()


def run(passed: Tensor) -> Out:
    import probixi_native

    check(passed)
    col, hit = probixi_native.candidates_first_pass(passed.contiguous().numpy(), threads())
    return Out(torch.from_numpy(col), torch.from_numpy(hit))
