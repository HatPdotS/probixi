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
- ``params``: ``adu_per_photon``, the variance per unit of signal of a sum over
  the whole spot; ``n_bg`` (the calibrated annulus pixel count, 0 for none: it
  scales ``bg_model_var`` only); ``extent``, the stamp half-width, at least
  ``ceil(max r_out)`` (a host number, so the step needs no sync); ``var_scale2``,
  the factor ``var`` carries beyond the model's variance (divided out); ``rho``,
  the neighbour correlations as ``((dy, dx), r)`` pairs.
- ``sigma``: the noise model's (``indexer.integrate.sum_variance``): the variance
  of the disk sum less ``n / nb`` times the annulus sum under ``var / var_scale2``
  and ``rho``, plus ``adu_per_photon`` times the positive intensity.
- ``read``, ``local_coef``, ``local_mask`` (keywords, (H, W) or None): the read
  variance, and the model background's local term (``w / count`` of each
  pixel's local annulus, ``indexer.integrate.local_coefficient``, and the pixels
  it averages), for ``model_var``.
- ``Out`` (N,) each: ``intensity``, ``sigma``, ``peak``, ``background``,
  ``n_pixels``, ``bg_model``, ``bg_model_var``, ``n_total``, ``n_masked``,
  ``model_var`` (the noise model's variance of the disk sum less ``bg_model``:
  ``indexer.integrate.model_background_variance``, every disk pixel within
  ``params.disk_extent`` of its centre, 0 for ``extent``) and ``model_var_photon``,
  its photon part.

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
    var_scale2: float = 1.0
    rho: tuple = ()
    disk_extent: int = 0
    local_radii: tuple = (4, 9)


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
    model_var: "Tensor"
    model_var_photon: "Tensor"


STEP = Step(
    "integrate",
    reference="probixi.steps.integrate.reference:integrate",
    items="crystals",
    item_args=("positions", "frame"),
    compare=dict(
        intensity=Close(), sigma=Close(), peak=Close(), background=Close(), bg_model=Close(),
        bg_model_var=Close(), n_pixels=Exact(), n_total=Exact(), n_masked=Exact(), model_var=Close(),
        model_var_photon=Close(),
    ),
)
