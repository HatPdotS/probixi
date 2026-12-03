"""Candidate ranking and first-match selection over a batch of frames.

Pure functions on padded (F, K) tensors, with no host sync. The indexer's
candidate stage uses them to replace "for each frame, try candidates in rank
order until one passes" by "refine and check R candidates of every frame at
once, then take each frame's first that passes" (docs/design/pure-cores.md,
speculate and select).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class Ranked(NamedTuple):
    #: (F, K) candidate indices, eligible ones first, each group in rank order
    order: Tensor
    #: (F,) eligible candidates per frame
    n_eligible: Tensor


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
    ``min_indexed`` peaks) first. All inputs (F, K)."""
    rmsd_max = torch.where(valid, rmsd, 0.0).amax(-1, keepdim=True).clamp_min(1e-12)
    score = soft - rmsd / (rmsd_max * 1e3)
    score = torch.where(valid, score, -torch.inf)
    by_score = torch.argsort(score, dim=-1, descending=True)
    eligible = (valid & (n_indexed >= min_indexed)).gather(-1, by_score)
    # a stable sort on "not eligible" keeps the rank order within each group
    regroup = torch.argsort((~eligible).to(torch.int8), dim=-1, stable=True)
    return Ranked(by_score.gather(-1, regroup), eligible.sum(-1))


def take(ranked: Ranked, start: int, count: int) -> tuple[Tensor, Tensor]:
    """The eligible candidates of rank ``start`` .. ``start + count - 1`` of every
    frame: indices (F, count), clamped into range, and a mask of the real ones."""
    k = ranked.order.shape[-1]
    ranks = torch.arange(start, start + count, device=ranked.order.device)
    index = ranked.order[:, ranks.clamp_max(k - 1)]
    return index, ranks[None, :] < ranked.n_eligible[:, None]


def first_pass(passed: Tensor) -> tuple[Tensor, Tensor]:
    """Per frame, the first column where ``passed`` (F, R) is true, and whether
    there is one."""
    return torch.argmax(passed.to(torch.int8), dim=-1), passed.any(-1)
