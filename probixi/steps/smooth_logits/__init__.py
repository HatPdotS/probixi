"""smooth_logits: the mask-weighted local average of the per-pixel log odds.

``smooth_logits(logits, kernel, mask=None, den=None) -> Out(smoothed)``

- ``logits`` (B, H, W), or (H, W) for one frame: float32 or float64.
- ``kernel`` (k, k), k odd: a separable symmetric kernel ``outer(g, g)`` (the
  peak finder's 5 x 5 Gaussian, sigma 1). Every backend correlates with its
  1-D factor ``a = kernel[:, c] / sqrt(kernel[c, c])``, cast to the dtype of
  ``logits``.
- ``mask`` (H, W) bool, the same for every frame, or None.
- ``den`` (H, W): the normaliser at each pixel, ``mask_denominator(mask,
  kernel)`` (a setup step per mask). Required with a mask, ignored without.
- ``smoothed``, the shape and dtype of ``logits``:
  ``(Σ_window outer(a, a) · m · logits) / den`` with a mask, the plain
  ``Σ_window outer(a, a) · logits`` without. The window is reflect-padded at
  the border without repeating the edge pixel (torch's ``reflect``), and for
  frames narrower than the kernel the reflection repeats, as numpy's
  ``reflect`` does; a frame one pixel wide reflects onto itself. So every
  size has a value, where ``F.pad(mode="reflect")`` refused a frame of k // 2
  pixels or fewer.

Rows first, then columns, each a sum over the taps in order. Items are frames;
admission is all or none (a kernel takes every size). The reference computes
in the dtype of ``logits`` as shifted multiply-adds, not through cuDNN, whose
float32 convolutions may round to TF32; so do the kernels (Triton and Rust,
float32 and float64).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Out(NamedTuple):
    smoothed: "Tensor"


STEP = Step(
    "smooth_logits",
    reference="probixi.steps.smooth_logits.reference:smooth_logits",
    backends={
        "triton": "probixi.steps.smooth_logits.triton",
        "rust": "probixi.steps.smooth_logits.rust",
    },
    items="frames",
    compare=dict(smoothed=Close()),
)
