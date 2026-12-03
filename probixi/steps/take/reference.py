from __future__ import annotations

import torch
from torch import Tensor

from . import Out, Params, check


def take(order: Tensor, n_eligible: Tensor, params: Params) -> Out:
    check(order, n_eligible, params)
    F, K = order.shape
    ranks = torch.arange(params.start, params.start + params.count, device=order.device)
    real = ranks[None, :] < n_eligible[:, None]
    if K == 0:  # no column to take
        return Out(order.new_zeros((F, params.count)), real)
    return Out(order[:, ranks.clamp_max(K - 1)], real)
