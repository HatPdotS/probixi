"""pair_cc: correlation of each crystal's intensities with its partners'.

``pair_cc(offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners, params)
-> Out(cc, novl)``

- ``offsets`` (n + 1,) int32/int64: crystal ``i``'s reflections are rows
  ``offsets[i]:offsets[i + 1]`` of both sides, sorted by key (ASU slot or
  packed hkl). Rows outside every run are ignored.
- ``keys_a``, ``vals_a``, ``groups_a``: the crystals' reflections as seen
  (``groups_a``: resolution group of each; a group outside
  ``0..n_groups - 1`` masks the reflection); ``keys_b``, ``vals_b``: the
  partners' reflections. Keys and groups int32/int64, values float32/float64.
- ``partners`` (n, C) int32/int64: C partner crystals per crystal.
- ``cc`` (n, C), the values' dtype: the mean over the ``n_groups`` groups of
  the Pearson CC on shared reflections (a key of crystal ``i`` matches the
  first equal key of partner ``j``'s run); a group with fewer than two shared
  reflections, or no spread on either side, adds 0. ``novl`` (n, C) int32: the
  shared reflections over all groups.

Items are crystals. Sums are float64 on every backend (float32 for the
reference on MPS). No backend reads anything on the host: run lengths bound
nothing, the reference walks the (reflection, partner) grid in chunks sized
by shapes, and each kernel finds its own search depth per run. This step runs
once per merge, in the ambiguity resolution (``probixi.ambigator``).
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
    backends={"triton": "probixi.steps.pair_cc.triton", "rust": "probixi.steps.pair_cc.rust"},
    items="crystals",
    compare=dict(cc=Close(), novl=Exact()),
)
