from __future__ import annotations

from typing import Optional

from torch import Tensor

from ...indexer.refine import RefineResult, _refine_orientations_torch
from . import Params


def refine_orientations(
    A: list[Tensor], q: list[Tensor], weights: Optional[list], params: Params
) -> list[RefineResult]:
    return _refine_orientations_torch(
        A,
        q,
        params.q_tolerance,
        params.lr,
        params.max_iters,
        params.reassign_every,
        params.min_indexed,
        weights,
    )
