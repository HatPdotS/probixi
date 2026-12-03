"""Candidate ranking and first-match selection over a batch of frames.

Pure functions on padded (F, K) tensors, with no host sync. The indexer's
candidate stage uses them to replace "for each frame, try candidates in rank
order until one passes" by "refine and check R candidates of every frame at
once, then take each frame's first that passes" (docs/design/pure-cores.md,
speculate and select).

``rank``, ``take`` and ``first_pass`` are the steps of the same names
(``probixi/steps/rank``, ``take``, ``first_pass``); the functions here keep
their old signatures and call the steps. ``pad_frames`` is driver packing.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..steps.first_pass import STEP as _first_pass
from ..steps.rank import STEP as _rank
from ..steps.rank import Out as Ranked  # (F, K) order, eligible first; (F,) n_eligible
from ..steps.rank import Params as _RankParams
from ..steps.take import STEP as _take
from ..steps.take import Params as _TakeParams

__all__ = ["Ranked", "first_pass", "pad_frames", "rank", "take"]


def pad_frames(values: list[Tensor], fill: float = 0.0) -> tuple[Tensor, Tensor]:
    """Stack per-frame (K_f, ...) tensors into (F, K_max, ...) and a (F, K_max)
    mask of real entries; K_f are host-known shapes."""
    k_max = max(len(v) for v in values)
    first = values[0]
    out = first.new_full((len(values), k_max, *first.shape[1:]), fill)
    valid = torch.zeros(len(values), k_max, dtype=torch.bool, device=first.device)
    for f, v in enumerate(values):
        out[f, : len(v)] = v
        valid[f, : len(v)] = True
    return out, valid


def rank(soft: Tensor, rmsd: Tensor, n_indexed: Tensor, valid: Tensor, min_indexed: int) -> Ranked:
    """Rank each frame's candidates by c-weighted inliers, the rmsd breaking
    near-ties (at most 1e-3 of a unit), and put the eligible ones (at least
    ``min_indexed`` peaks) first. All inputs (F, K). The step ``rank``."""
    return _rank(soft, rmsd, n_indexed, valid, _RankParams(int(min_indexed)))


def take(ranked: Ranked, start: int, count: int) -> tuple[Tensor, Tensor]:
    """The eligible candidates of rank ``start`` .. ``start + count - 1`` of every
    frame: indices (F, count), clamped into range, and a mask of the real ones.
    The step ``take``."""
    return tuple(_take(ranked.order, ranked.n_eligible, _TakeParams(int(start), int(count))))


def first_pass(passed: Tensor) -> tuple[Tensor, Tensor]:
    """Per frame, the first column where ``passed`` (F, R) is true, and whether
    there is one. The step ``first_pass``."""
    return tuple(_first_pass(passed))
