"""pair_cc: correlation of each crystal's intensities with its partners'.

``pair_cc(offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners, params)
-> Out(cc, novl)``

- ``offsets`` (n + 1,): crystal ``i``'s reflections are
  ``keys[offsets[i]:offsets[i + 1]]``, sorted by key (packed hkl).
- ``keys_a``, ``vals_a``, ``groups_a``: the crystals' reflections as seen
  (``groups_a``: resolution group of each); ``keys_b``, ``vals_b``: the
  partners' reflections.
- ``partners`` (n, C): C partner crystals per crystal.
- ``cc`` (n, C) float32: the mean over groups of the Pearson CC on shared
  reflections; ``novl`` (n, C) int32: the shared reflections.

Both implementations read the longest run on the host (one sync per call); this
step runs once per merge, in the ambiguity resolution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    n_groups: int


class Out(NamedTuple):
    cc: "Tensor"
    novl: "Tensor"


STEP = Step(
    "pair_cc",
    reference="probixi.steps.pair_cc.reference:pair_cc",
    backends={"triton": "probixi.steps.pair_cc.triton"},
    items="crystals",
    compare=dict(cc=Close(), novl=Exact()),
)
