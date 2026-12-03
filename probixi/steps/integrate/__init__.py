"""integrate: disk-minus-annulus integration of every reflection of every crystal.

``integrate(positions, frame, radii, raw, var, mean, valid, params) -> Out``

- ``positions``: ``Ragged`` over crystals, each crystal's predicted (row, col)
  (N, 2); a crystal's reflections own a pixel among themselves only, the
  nearest centre taking it (ties: the lower index), as when each crystal is
  integrated alone (``indexer.integrate.integrate_rings``).
- ``frame`` (C,) int64: each crystal's frame in the maps below.
- ``radii`` (N, 3): each reflection's disk, inner and outer annulus radius (px).
- ``raw``, ``var``, ``mean`` (F, H, W): each frame's counts (excess + mean),
  the noise model's variance and mean; ``valid`` (F, H, W) bool.
- ``params``: ``adu_per_photon``; ``n_bg`` (the calibrated annulus pixel count,
  0 for none); ``extent``, the stamp half-width, at least ``ceil(max r_out)``
  (a host number, so the step needs no sync).
- ``Out`` (N,) each: ``intensity``, ``sigma``, ``peak``, ``background``,
  ``n_pixels``, ``bg_model``, ``bg_model_var``, ``n_total``, ``n_masked``.

Items are crystals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    adu_per_photon: float = 1.0
    n_bg: float = 0.0
    extent: int = 8


class Out(NamedTuple):
    intensity: "Tensor"
    sigma: "Tensor"
    peak: "Tensor"
    background: "Tensor"
    n_pixels: "Tensor"
    bg_model: "Tensor"
    bg_model_var: "Tensor"
    n_total: "Tensor"
    n_masked: "Tensor"


STEP = Step(
    "integrate",
    reference="probixi.steps.integrate.reference:integrate",
    items="crystals",
    item_args=("positions", "frame"),
    compare=dict(
        intensity=Close(), sigma=Close(), peak=Close(), background=Close(), bg_model=Close(),
        bg_model_var=Close(), n_pixels=Exact(), n_total=Exact(), n_masked=Exact(),
    ),
)
