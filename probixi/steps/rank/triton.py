from __future__ import annotations

from torch import Tensor

from .._dispatch import Accept
from . import RMSD_FLOOR, Out, Params, check, refusal

DEVICE = "cuda"


def accepts(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, params: Params) -> Accept:
    why = refusal(soft, rmsd, n_indexed, valid)
    return Accept.none(why) if why else Accept.all()


def run(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, params: Params) -> Out:
    from ...kernels.candidates import rank

    check(soft, rmsd, n_indexed, valid)
    return Out(*rank(soft, rmsd, n_indexed, valid, params.min_indexed, RMSD_FLOOR))
