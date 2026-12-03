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

Backends: the torch reference; Triton (CUDA) and Rust (CPU), each in float32
and float64 as the reference. The kernels invert 3x3 matrices by adjugate over
determinant where the reference factorises (LU), so ``valid`` can differ only
where a matrix is singular to rounding (a determinant at zero, a tie). Where
the cell is invalid (a singular ``A``, a cosine out of range, gamma of 0 or pi,
cz^2 <= 0), ``B`` is the identity and ``U = A``; the ``cell`` of a singular
``A`` is unspecified (nan or inf).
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


def targets(params: Params) -> tuple:
    """The target's edges and angles, each sorted ascending, as host floats."""
    t = [float(x) for x in params.target]
    return tuple(sorted(t[:3])), tuple(sorted(t[3:]))


def constants(params: Params) -> tuple:
    """What the kernels take of ``params``: the sorted target edges, the sorted
    target angles, edge_tolerance and angle_tolerance (8 floats)."""
    edges, angles = targets(params)
    return (*edges, *angles, float(params.edge_tolerance), float(params.angle_tolerance))


STEP = Step(
    "cell_check",
    reference="probixi.steps.cell_check.reference:cell_check",
    backends={"triton": "probixi.steps.cell_check.triton", "rust": "probixi.steps.cell_check.rust"},
    items="crystals",
    item_args=("A",),
    compare=dict(cell=Close(), B=Close(), U=Close(), valid=Exact(), match=Exact()),
)
