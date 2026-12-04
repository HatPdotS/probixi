"""seed: candidate orientations of every frame from its peaks, by the target cell.

``seed(q, weights, B_target, params) -> Out(A)``

``indexer.seed.sphere_seed_candidates`` for a batch of frames at once: each
frame's peaks score the target's a-axis over ``n_directions`` directions
(``cos 2 pi (t . q)``, weighted by the peaks' posteriors), the best
``top_directions`` with both signs are spun about in ``n_spin`` steps, and the
``top_k`` rotations with the most induced inlier weight are the frame's
candidates ``U B_target``.

- ``q``: ``Ragged`` over frames, (N_f, 3) in 1/A; a frame needs 2 peaks.
- ``weights``: ``Ragged`` over frames (N_f,), or None (every peak 1).
- ``B_target`` (3, 3).
- ``Out.A`` (F, K, 3, 3) with ``K = min(top_k, 2 top_directions n_spin)``;
  a frame with fewer than 2 peaks has none: ``count(params, n)`` gives each
  frame's number from its size alone, so no sync is needed to use them.

Items are frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    q_tolerance: float = 0.02
    n_directions: int = 6000
    n_spin: int = 120
    top_directions: int = 32
    top_k: int = 64


class Out(NamedTuple):
    A: "Tensor"


def directions(params: Params) -> int:
    """How many directions the target axis is scored over: a Fibonacci
    hemisphere of ``n_directions`` and its mirror."""
    return 2 * int(params.n_directions)


def count(params: Params, n_peaks: int) -> int:
    """A frame's number of candidates, from its peak count."""
    if n_peaks < 2:
        return 0
    m = min(2 * params.top_directions, directions(params))
    return min(params.top_k, m * params.n_spin)


STEP = Step(
    "seed",
    reference="probixi.steps.seed.reference:seed",
    backends={"triton": "probixi.steps.seed.triton"},
    items="frames",
    item_args=("q", "weights"),
    compare=dict(A=Close()),
)
