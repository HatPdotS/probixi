"""refine_cells: refine orientation and unit cell of many crystals at once.

``refine_cells(A, q, hkl, indexed, wavelength, params) -> Out``

Levenberg-Marquardt over the axis-angle rotation and the template's free cell
parameters, with each peak's residual whitened across and along the scattered
beam, a Gaussian prior of a third of the cell-match window on each cell
parameter, and the hkl reassigned between rounds. Float64 throughout.

- ``A`` (C, 3, 3): starting orientation matrices.
- ``q``, ``hkl``, ``indexed``: ``Ragged`` over crystals, the crystal's peaks
  (N_c, 3) float, (N_c, 3) int64, (N_c,) bool. Crystals of one frame share
  that frame's peaks (each has its own copy).
- ``wavelength`` (C,) float64: 0 for none (then every residual counts as
  across the beam).
- ``A`` (C, 3, 3) float64, ``hkl`` and ``indexed`` (``Ragged``, new),
  ``rmsd`` (C,) float64, ``improved`` (C,) bool (the whitened mean square did
  not grow), ``dead`` (C,) bool (too few peaks for the parameters, a singular
  system or a non-finite result: discard the crystal's output).

Items are crystals. No host sync; the driver reads ``dead`` and ``improved``.
Every backend computes in float64: the reference on the device of its
inputs, the Triton kernel on CUDA (one program per crystal) and the Rust kernel
on the CPU (one task per crystal, peaks in float32 or float64).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor

    from .._ragged import Ragged


class Params(NamedTuple):
    #: the template's free cell parameters: columns of T (6 entries each), p = p0 + T r
    dofs: tuple
    q_tolerance: float
    iters: int = 8
    rounds: int = 2
    edge_tolerance: float = 0.05
    angle_tolerance: float = math.radians(3.0)


class Out(NamedTuple):
    A: "Tensor"
    hkl: "Ragged"
    indexed: "Ragged"
    rmsd: "Tensor"
    improved: "Tensor"
    dead: "Tensor"


def dofs_of(cell) -> tuple:
    """``Params.dofs`` for a target cell (its lattice type and unique axis)."""
    import torch

    from ...indexer.refine import _cell_dofs

    T, _ = _cell_dofs(cell, torch.float64, torch.device("cpu"))
    return tuple(tuple(col) for col in T.T.tolist())


STEP = Step(
    "refine_cells",
    reference="probixi.steps.refine_cells.reference:refine_cells",
    backends={"triton": "probixi.steps.refine_cells.triton", "rust": "probixi.steps.refine_cells.rust"},
    items="crystals",
    item_args=("A", "q", "hkl", "indexed", "wavelength"),
    compare=dict(A=Close(), rmsd=Close(), hkl=Exact(), indexed=Exact(), improved=Exact(), dead=Exact()),
)
