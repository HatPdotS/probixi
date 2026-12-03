from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params, check, refusal

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("candidates_rank_f32") or has("candidates_rank_f64")


def accepts(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, params: Params) -> Accept:
    why = refusal(soft, rmsd, n_indexed, valid)
    return Accept.none(why) if why else Accept.all()


def run(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, params: Params) -> Out:
    import probixi_native

    check(soft, rmsd, n_indexed, valid)
    fn = probixi_native.candidates_rank_f64 if soft.dtype == torch.float64 else probixi_native.candidates_rank_f32
    order, n_eligible = fn(
        soft.contiguous().numpy(),
        rmsd.contiguous().numpy(),
        n_indexed.to(torch.int64).contiguous().numpy(),
        valid.contiguous().numpy(),
        int(params.min_indexed),
        threads(),
    )
    return Out(torch.from_numpy(order), torch.from_numpy(n_eligible))
