"""project: lab-frame q to detector positions.

``project(q, bases, consts) -> Out(xy)``

- ``q`` (N, 3) in 1/A; ``bases`` and ``consts`` as for ``lift``.
- ``xy`` (N, 2): (row, col) in pixels where ``S = lambda q + s0`` meets the
  detector plane; NaN on no panel when there are panels.

Items are reflections. The reference and the Rust kernel compute in the dtype
of their inputs (float32 or float64); the Triton kernel takes float32 only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Out(NamedTuple):
    xy: "Tensor"


STEP = Step(
    "project",
    reference="probixi.steps.project.reference:project",
    backends={"triton": "probixi.steps.project.triton", "rust": "probixi.steps.project.rust"},
    items="reflections",
    item_args=("q",),
    compare=dict(xy=Close()),
)
