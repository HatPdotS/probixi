"""label_components: the 8-connected components of a mask, numbered.

``label_components(mask) -> Out(labels, count, foreground)``

The blob labelling of the peak finder (``peakfinding.peaks.blobs.
label_connected_components``): pixels are connected to their eight neighbours
within one frame; a stack (B, H, W) is labelled as one image whose frames
never touch.

- ``mask`` (H, W) or (B, H, W) bool.
- ``labels``: int64 of the mask's shape, 0 on the background and the blob id
  elsewhere. Ids run 1..count in the raster order of each blob's first pixel
  (frame-major over a stack).
- ``count`` (int): the number of blobs, a host number (both backends read it
  back once).
- ``foreground`` (K,) int64: the foreground pixels' flat indices, in raster
  order.

The reference is the former torch code: min-label propagation over the
foreground's adjacency graph with pointer jumping, at most 64 rounds, which
reaches the components long before for blobs of any shape found in frames.
The Triton backend is union-find (probixi/kernels/components.py), exact for
any size, with the same ids. Items: the whole call (ids run over the stack).

Tolerances: every field Exact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Out(NamedTuple):
    labels: "Tensor"
    count: int
    foreground: "Tensor"


def check(mask) -> None:
    """Raise ValueError unless the mask fits the step (host metadata only)."""
    if mask.ndim not in (2, 3):
        raise ValueError(f"mask must be (H, W) or a stack (B, H, W), not {tuple(mask.shape)}")


STEP = Step(
    "label_components",
    reference="probixi.steps.label_components.reference:label_components",
    backends={"triton": "probixi.steps.label_components.triton"},
    compare=dict(labels=Exact(), foreground=Exact()),
)
