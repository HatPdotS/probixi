"""cell_check: cell, B and U of many orientation matrices, and the cell match.

``cell_check(A, params) -> Out(cell, B, U, valid, match)``

The vectorised form of ``lattice.B_to_cell``, ``lattice.cell_to_B``,
``U = A B^-1`` and ``Indexer._cell_matches_target``.

- ``A`` (C, 3, 3).
- ``cell`` (C, 6) float64: a, b, c (A), alpha, beta, gamma (rad).
- ``B``, ``U`` (C, 3, 3) in the dtype of ``A``.
- ``valid`` (C,) bool: where the scalar functions would raise (a singular
  matrix, an angle cosine outside [-1, 1], gamma of 0 or pi, cz^2 <= 0) the
  crystal is invalid.
- ``match`` (C,) bool: valid, every sorted edge within ``edge_tolerance``
  (relative) of the target's, every sorted angle within ``angle_tolerance``.

Items are crystals. No host sync.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: target a, b, c (A), alpha, beta, gamma (rad)
    target: tuple
    edge_tolerance: float = 0.05
    angle_tolerance: float = math.radians(3.0)


class Out(NamedTuple):
    cell: "Tensor"
    B: "Tensor"
    U: "Tensor"
    valid: "Tensor"
    match: "Tensor"


STEP = Step(
    "cell_check",
    reference="probixi.steps.cell_check.reference:cell_check",
    items="crystals",
    item_args=("A",),
    compare=dict(cell=Close(), B=Close(), U=Close(), valid=Exact(), match=Exact()),
)
