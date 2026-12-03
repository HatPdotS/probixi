"""matched_filter: one matched-filter kernel's response on a stack of z maps.

``matched_filter(z, kernel, mask, den, params) -> Out(T)``

- ``z`` (B, H, W), or (H, W) for one frame: whitened residuals, float32 or
  float64.
- ``kernel`` (k, k), k odd: a separable symmetric kernel ``outer(g, g)``
  (the Gaussian bank of ``PeakFinder``, σ 1, 1.6, 2.4 at k 7, 11, 15). The
  filter is ``u = kernel / ||kernel||``.
- ``mask`` (H, W) bool: valid pixels, the same for every frame.
- ``den`` (H, W): ``Σ u² m`` at each pixel, zero-padded at the border
  (``matched_filter_denominator``, a setup step per mask and kernel).
- ``params.scale``: the response is divided by it (the batched pipeline's
  ``mf_scale``, the background spread of the filter under neighbour
  correlations); 1 for none.
- ``T``, the shape and dtype of ``z``:
  ``Σ_window u·m·z / sqrt(max(den, 1e-12)) / scale``, zero-padded at the
  border, so ``T`` has unit variance under the null however much of ``u`` the
  mask hides.

The peak finder takes ``max`` of ``T`` over the bank. Items are frames;
admission is all or none (a kernel takes every size). The reference computes
in the dtype of ``z``, as shifted multiply-adds rather than cuDNN's
convolution, which takes TF32 for large float32 inputs on GH200; so do the
kernels (Triton and Rust: float32 and float64).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: divisor of the response (per kernel; the batched pipeline's mf_scale), 1 for none
    scale: float = 1.0


class Out(NamedTuple):
    T: "Tensor"


STEP = Step(
    "matched_filter",
    reference="probixi.steps.matched_filter.reference:matched_filter",
    backends={
        "triton": "probixi.steps.matched_filter.triton",
        "rust": "probixi.steps.matched_filter.rust",
    },
    items="frames",
    compare=dict(T=Close()),
)
