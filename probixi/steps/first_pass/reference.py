from __future__ import annotations

import torch
from torch import Tensor

from . import Out, check


def first_pass(passed: Tensor) -> Out:
    check(passed)
    F, R = passed.shape
    if R == 0:  # argmax needs a column; nothing passed
        return Out(torch.zeros(F, dtype=torch.long, device=passed.device), passed.new_zeros(F, dtype=torch.bool))
    # argmax gives the first of equal maxima: the first true column, else 0
    return Out(torch.argmax(passed.to(torch.int8), dim=-1), passed.any(-1))
