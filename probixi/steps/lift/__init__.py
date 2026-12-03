"""lift: detector positions to lab-frame q.

``lift(pos, bases, consts) -> Out(q)``

- ``pos`` (N, 2): (row, col) in pixels.
- ``bases`` (P, 10): per panel ``[min_ss, max_ss, min_fs, max_fs, cx, cy,
  fs_x, fs_y, ss_x, ss_y]``; P = 0 is the flat beam-centre map.
- ``consts`` (5,): ``[bc_row, bc_col, pix_A, clen_A, wavelength_A]``.
- ``q`` (N, 3): ``(s_hat - s0) / lambda`` in 1/A, the beam along +z.

Items are peaks. The reference and the Rust kernel compute in the dtype of
their inputs (float32 or float64); the Triton kernel takes float32 only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Out(NamedTuple):
    q: "Tensor"


STEP = Step(
    "lift",
    reference="probixi.steps.lift.reference:lift",
    backends={"triton": "probixi.steps.lift.triton", "rust": "probixi.steps.lift.rust"},
    items="peaks",
    item_args=("pos",),
    compare=dict(q=Close()),
)
