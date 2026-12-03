"""select_seed_peaks: the peaks of one frame that seed its orientations.

``select_seed_peaks(q, intensities, params) -> Out(index, capped)``

The pure form of ``Indexer._seed_keep_indices``: the ``params.cap``
(``SeedConfig.max_seed_peaks``, 80) brightest peaks, or, without intensities,
the ``cap`` peaks of lowest ``|q|``.

- ``q`` (N, 3) float32 or float64: the frame's peaks in reciprocal space.
- ``intensities`` (N,) or None. Intensities of another length are ignored, as
  ``_seed_keep_indices`` ignores them: the peaks are then chosen by ``|q|``.
- ``index`` (K,) int64 on the device of the ranked tensor. With ``cap <= 0``
  or ``N <= cap`` every peak is kept, in its own order: ``index`` is
  ``arange(N)``. Otherwise ``K = cap`` and ``index`` lists the chosen peaks
  best first.
- ``capped`` () bool: whether peaks were dropped (``0 < cap < N``). It follows
  from the shapes alone, so the driver can also read it from
  ``index.shape[0] < N`` without a sync; ``_seed_keep_indices`` returns None
  where it is false.

The order is total, so every backend gives the same indices:

- brightest first: intensities in descending order, NaN above +inf, -0.0
  equal to +0.0, equal intensities in index order (lower first);
- lowest ``|q|`` first: ``s = (x*x + y*y) + z*z``, each operation rounded in
  the dtype of ``q`` (no fused multiply-add), in ascending order, NaN last,
  equal ``s`` in index order. ``s`` orders as ``|q|`` does except where the
  square root rounds two values together, which ``torch.topk`` broke
  arbitrarily before.

Both are a descending sort of an int64 key (``reference.ordered``: the
float's bits made monotonic; ``reference.nearness`` for ``|q|``), stable in
the index. ``_seed_keep_indices`` used
``torch.topk``, whose order of equal values is unspecified; elsewhere the
indices are the same.

Items are frames: one call is one frame, and its peaks are ranked together, so
a call is taken whole or not at all. No host sync: the branch follows from
host shapes. The reference runs on cpu, cuda and mps; the kernels take
float32 and float64 (``q`` for the ``|q|`` branch, ``intensities`` for the
brightness branch) and refuse other dtypes. Gradients do not matter: the
output is an index.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: peaks kept (``SeedConfig.max_seed_peaks``); <= 0 keeps every peak
    cap: int = 80


class Out(NamedTuple):
    index: "Tensor"
    capped: "Tensor"


#: what a call does, from host shapes: keep every peak, or rank by brightness
#: or by |q|
ALL, BRIGHTEST, NEAREST = "all", "brightest", "nearest"


def branch(q: "Tensor", intensities: Optional["Tensor"], params: Params) -> str:
    """Which selection a call makes; host shapes only, no sync."""
    n = q.shape[0]
    if params.cap <= 0 or n <= params.cap:
        return ALL
    if intensities is not None and intensities.shape[0] == n:
        return BRIGHTEST
    return NEAREST


def keep_all(q: "Tensor") -> Out:
    """Every peak, in its own order: the output where nothing is dropped."""
    import torch

    return Out(
        torch.arange(q.shape[0], device=q.device),
        torch.zeros((), dtype=torch.bool, device=q.device),
    )


def refusal(q: "Tensor", intensities: Optional["Tensor"], params: Params, device_type: str) -> Optional[str]:
    """Why a kernel on ``device_type`` cannot take this call (dtype or device),
    or None. Only the tensor that is ranked matters."""
    import torch

    b = branch(q, intensities, params)
    if b == ALL:
        return None
    values = intensities if b == BRIGHTEST else q
    name = "intensities" if b == BRIGHTEST else "q"
    if values.dtype not in (torch.float32, torch.float64):
        return f"{name} of {values.dtype}: the kernels rank float32 or float64"
    if b == BRIGHTEST and values.dim() != 1:
        return f"intensities of shape {tuple(values.shape)}: the kernels take (N,)"
    if b == NEAREST and (values.dim() != 2 or values.shape[1] != 3):
        return f"q of shape {tuple(values.shape)}: the kernels take (N, 3)"
    if values.device.type != device_type:
        return f"{name} on {values.device.type}"
    return None


STEP = Step(
    "select_seed_peaks",
    reference="probixi.steps.select_seed_peaks.reference:select_seed_peaks",
    backends={
        "triton": "probixi.steps.select_seed_peaks.triton",
        "rust": "probixi.steps.select_seed_peaks.rust",
    },
    items="frames",
    compare=dict(index=Exact(), capped=Exact()),
)
