"""predict: which hkl of a shared box diffract for each crystal, and where in q.

``predict(A, box, q_max, eta, wavelength, params) -> Out(keep, q)``

- ``A`` (C, 3, 3): the crystals' orientation matrices, ``q = A hkl``.
- ``box`` (M, 3): the candidate hkl (``indexer.predict._hkl_box``), one box for
  every crystal. A box at least as large as each crystal's own gives each
  crystal the same reflections, in the same order, as its own box would: the
  box bounds come from the lengths of the direct lattice vectors, which a
  rotation does not change.
- ``q_max``, ``eta``, ``wavelength`` (C,): each crystal's |q| limit, mosaicity
  (rad) and its frame's wavelength (A).
- ``Out.keep`` (C, M) bool: the reflection is within ``q_max``, scatters
  forward and lies on the Ewald shell within the predicted rocking width
  (``indexer.predict.predict_reflections``); ``Out.q`` (C, M, 3) and
  ``Out.resolution`` (C, M), its |q|.

Items are crystals. Where on the detector a kept reflection lands is the step
``project``; the driver compacts ``keep`` (``Indexer._integrate_results``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    r_size: float = 0.0
    bandwidth: float = 0.0
    predict_sigma: float = 1.5
    partiality_threshold: float = 0.0025


class Out(NamedTuple):
    keep: "Tensor"
    q: "Tensor"
    resolution: "Tensor"


STEP = Step(
    "predict",
    reference="probixi.steps.predict.reference:predict",
    items="crystals",
    item_args=("A", "q_max", "eta", "wavelength"),
    compare=dict(keep=Exact(), q=Close(), resolution=Close()),
)
