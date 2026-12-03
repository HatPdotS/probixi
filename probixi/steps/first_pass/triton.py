from __future__ import annotations

from torch import Tensor

from .._dispatch import Accept
from . import Out, check, refusal

DEVICE = "cuda"


def accepts(passed: Tensor) -> Accept:
    why = refusal(passed)
    return Accept.none(why) if why else Accept.all()


def run(passed: Tensor) -> Out:
    from ...kernels.candidates import first_pass

    check(passed)
    return Out(*first_pass(passed))
