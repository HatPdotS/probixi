"""take: a chunk of ranks of every frame's ranked candidates.

``take(order, n_eligible, params) -> Out(index, real)``

The candidate stage of indexing (docs/design/pure-cores.md, speculate and
select) takes the eligible candidates of ranks ``start .. start + count - 1``
of every frame, from :mod:`probixi.steps.rank`'s output:

- ``order`` (F, K) int64: each frame's candidate indices in rank order.
- ``n_eligible`` (F,) int64: eligible candidates per frame (the first ones of
  ``order``).
- ``index`` (F, count), the dtype of ``order``: ``order[f, min(r, K - 1)]`` for
  rank ``r = start + c``, so always a real column; 0 when K = 0.
- ``real`` (F, count) bool: ``r < n_eligible[f]``, the ranks that are eligible
  candidates.

Items are frames. A gather, exact on every backend; the kernels take int64
``order`` and ``n_eligible``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: the first rank taken
    start: int
    #: ranks taken
    count: int


class Out(NamedTuple):
    index: "Tensor"
    real: "Tensor"


def check(order, n_eligible, params: Params) -> None:
    """Raise ValueError for inputs or parameters the step does not take."""
    if order.dim() != 2:
        raise ValueError(f"take: order must be (F, K), not {tuple(order.shape)}")
    if tuple(n_eligible.shape) != (order.shape[0],):
        raise ValueError(f"take: n_eligible is {tuple(n_eligible.shape)}, order {tuple(order.shape)}")
    if params.start < 0 or params.count < 0:
        raise ValueError(f"take: start and count must be >= 0, not {params.start}, {params.count}")


def refusal(order, n_eligible) -> Optional[str]:
    """Why the kernels cannot take these inputs (dtype), or None."""
    import torch

    if order.dtype != torch.int64 or n_eligible.dtype != torch.int64:
        return f"order of {order.dtype}, n_eligible of {n_eligible.dtype}: the kernels take int64"
    return None


STEP = Step(
    "take",
    reference="probixi.steps.take.reference:take",
    backends={"triton": "probixi.steps.take.triton", "rust": "probixi.steps.take.rust"},
    items="frames",
    item_args=("order", "n_eligible"),
    compare=dict(index=Exact(), real=Exact()),
)
