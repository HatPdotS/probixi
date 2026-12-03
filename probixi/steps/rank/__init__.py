"""rank: order each frame's candidates for the cell check.

``rank(soft, rmsd, n_indexed, valid, params) -> Out(order, n_eligible)``

The candidate stage of indexing (docs/design/pure-cores.md, speculate and
select) on padded (F, K) tensors, one row per frame:

- ``soft`` (F, K) float32 or float64: the c-weighted inlier score.
- ``rmsd`` (F, K), the dtype of ``soft``: the refinement's rmsd.
- ``n_indexed`` (F, K) int32 or int64: indexed peaks per candidate.
- ``valid`` (F, K) bool: real candidates (the rest is padding).
- ``order`` (F, K) int64: candidate indices, the eligible ones (valid and at
  least ``min_indexed`` indexed peaks) first, then the others, each group by
  descending score ``soft - rmsd / (1e3 max(rmsd_max, 1e-12))``, where
  ``rmsd_max`` is the largest rmsd of the frame's valid candidates (0 when there
  is none): the rmsd breaks near-ties of ``soft``, by at most 1e-3. Padding
  scores ``-inf``. The order is total, so every backend gives the same one: a
  NaN score counts as the highest, ``-0`` equals ``+0``, and equal scores keep
  their candidate order (a stable sort).
- ``n_eligible`` (F,) int64: eligible candidates per frame.

Items are frames. Every backend computes the score in the dtype of ``soft``
with IEEE operations in the reference's order (no fused multiply-add, division
rounded to nearest), so ``order`` agrees exactly, ties included. The kernels
take float32 or float64 ``soft`` and ``rmsd`` of one dtype, int32 or int64
``n_indexed`` and bool ``valid``; the reference takes what torch promotes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: indexed peaks a candidate needs to be eligible
    min_indexed: int


class Out(NamedTuple):
    order: "Tensor"
    n_eligible: "Tensor"


#: the clamp of rmsd_max and the factor of the tie-break, as the reference has them
RMSD_FLOOR = 1e-12
TIE_SCALE = 1e3


def check(soft, rmsd, n_indexed, valid) -> None:
    """Raise ValueError unless the four inputs are (F, K) of one shape."""
    shape = tuple(soft.shape)
    if len(shape) != 2:
        raise ValueError(f"rank: soft must be (F, K), not {shape}")
    for name, t in (("rmsd", rmsd), ("n_indexed", n_indexed), ("valid", valid)):
        if tuple(t.shape) != shape:
            raise ValueError(f"rank: {name} is {tuple(t.shape)}, soft {shape}")


def refusal(soft, rmsd, n_indexed, valid) -> Optional[str]:
    """Why the kernels cannot take these inputs (dtype or gradients), or None."""
    import torch

    if soft.dtype not in (torch.float32, torch.float64):
        return f"{soft.dtype}: the kernels compute in float32 or float64"
    if rmsd.dtype != soft.dtype:
        return "soft and rmsd of different dtypes"
    if n_indexed.dtype not in (torch.int32, torch.int64):
        return f"n_indexed of {n_indexed.dtype}: the kernels take int32 or int64"
    if valid.dtype != torch.bool:
        return f"valid of {valid.dtype}: the kernels take bool"
    if soft.requires_grad or rmsd.requires_grad:
        return "the scores need gradients"
    return None


STEP = Step(
    "rank",
    reference="probixi.steps.rank.reference:rank",
    backends={"triton": "probixi.steps.rank.triton", "rust": "probixi.steps.rank.rust"},
    items="frames",
    item_args=("soft", "rmsd", "n_indexed", "valid"),
    compare=dict(order=Exact(), n_eligible=Exact()),
)
