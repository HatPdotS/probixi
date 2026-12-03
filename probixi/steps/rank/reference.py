from __future__ import annotations

import torch
from torch import Tensor

from . import RMSD_FLOOR, TIE_SCALE, Out, Params, check


def rank(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, params: Params) -> Out:
    check(soft, rmsd, n_indexed, valid)
    F, K = soft.shape
    if K == 0:  # amax needs a candidate; nothing to order
        empty = torch.empty((F, 0), dtype=torch.long, device=soft.device)
        return Out(empty, torch.zeros(F, dtype=torch.long, device=soft.device))
    rmsd_max = torch.where(valid, rmsd, 0.0).amax(-1, keepdim=True).clamp_min(RMSD_FLOOR)
    score = soft - rmsd / (rmsd_max * TIE_SCALE)
    # one total order on every device: -0 as +0 and every NaN the same (highest)
    # value, since CUDA sorts float bits; equal scores keep the candidate order
    score = torch.where(valid, score + 0.0, -torch.inf)
    score = torch.where(torch.isnan(score), torch.nan, score)
    by_score = torch.argsort(score, dim=-1, descending=True, stable=True)
    # in int64: torch would wrap min_indexed into the dtype of int32 counts
    eligible = (valid & (n_indexed.to(torch.int64) >= params.min_indexed)).gather(-1, by_score)
    # a stable sort on "not eligible" keeps the rank order within each group
    regroup = torch.argsort((~eligible).to(torch.int8), dim=-1, stable=True)
    return Out(by_score.gather(-1, regroup), eligible.sum(-1))
