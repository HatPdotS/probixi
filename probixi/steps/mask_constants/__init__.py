"""mask_constants: the peak finder's constants of one mask, in one setup step.

``mask_constants(mask, smooth_kernel, mf_kernels, params) -> Out(count, smooth_den, mf_den)``

- ``mask`` (H, W): valid pixels, bool (or real weights: the old functions
  took ``mask.to(dtype)``, and so does this step).
- ``smooth_kernel`` (kh, kw), both odd, or None: the posterior smoothing
  kernel (``PeakFinder._kernel``, a 5x5 Gaussian).
- ``mf_kernels``: a sequence of (k, k) kernels, k odd, possibly empty: the
  matched-filter bank (σ 1, 1.6, 2.4 at k 7, 11, 15).
- ``params.annulus``: ``(inner, outer)`` radii of the local-background box
  annulus, or None for no count. ``params.dtype``: the dtype of every output
  (``"float32"`` or ``"float64"``); the kernels are cast to it.

Outputs, each in ``params.dtype``:

- ``count`` (H, W) or None (``annulus_count``): the valid pixels with
  ``inner < |offset|_inf <= outer``, the mask zero outside the frame, at least
  1. As before, an inner radius below 1 cuts no hole, and an outer radius
  below 1 is the pixel itself.
- ``smooth_den`` (H, W) or None (``mask_denominator``): ``Σ K·m`` with the
  mask reflected at the border (torch's ``reflect``, the edge not repeated),
  at least 1e-12. Masks smaller than the kernel, which ``F.pad`` refused,
  reflect again at each end.
- ``mf_den`` (n, H, W), one per bank kernel (``matched_filter_denominator``):
  ``Σ u²·m`` with ``u = K / max(||K||, 1e-12)``, the mask zero outside the
  frame, not clamped.

These are the constants ``PeakFinder._pred`` recomputes whenever the mask
changes: one call there, one record, one set of values the driver passes on.
All three are correlations of the mask with a small kernel (a ±1 box
annulus, ``K``, ``u²``), so one kernel per backend computes them all.

Items are masks, one per call; admission is all or none (every size runs). The
reference correlates as shifted multiply-adds in ``params.dtype``, not with
cuDNN, which rounds float32 to TF32 for large inputs. Backends: the torch
reference; Triton (CUDA) and Rust (CPU), float32 and float64. No host sync.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: (inner, outer) radii of the local-background box annulus; None: no count
    annulus: Optional[tuple] = (4, 9)
    #: dtype of every output, "float32" or "float64"
    dtype: str = "float32"


class Out(NamedTuple):
    count: Optional["Tensor"]
    smooth_den: Optional["Tensor"]
    mf_den: "Tensor"


#: smooth_den's floor, the clamp of mask_denominator
SMOOTH_FLOOR = 1e-12
#: count's floor, the clamp of annulus_count
COUNT_FLOOR = 1.0


def dtype_name(dtype) -> str:
    """``"float32"`` for ``torch.float32``: a dtype as ``Params.dtype`` takes it."""
    return str(dtype).removeprefix("torch.")


STEP = Step(
    "mask_constants",
    reference="probixi.steps.mask_constants.reference:mask_constants",
    backends={
        "triton": "probixi.steps.mask_constants.triton",
        "rust": "probixi.steps.mask_constants.rust",
    },
    items="masks",
    compare=dict(count=Close(), smooth_den=Close(), mf_den=Close()),
)
