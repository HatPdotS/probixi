"""filter_blobs: which blobs pass the size, shape and peakedness cuts.

``filter_blobs(size, eccentricity, peakedness, response_max, params) -> Out(keep, cap)``

The pure form of ``peakfinding.peaks.blobs.filter_blobs`` with its
``footprint_cap``, on the four ``BlobStats`` fields they read.

- ``size`` (n,) int32 or int64: pixels per blob.
- ``eccentricity``, ``peakedness`` (n,) float32 or float64.
- ``response_max`` (n,) in the same dtype, or None: the largest matched-filter
  response per blob.
- ``keep`` (n,) bool: ``size_min <= size <= cap``, ``eccentricity <=
  eccentricity_max`` and ``peakedness >= peakedness_min``.
- ``cap`` (n,) in the dtype of ``response_max`` (else of ``eccentricity``): the
  size cap each blob was held to. With the footprint on (``footprint_scale``
  and a positive ``threshold`` given, and ``response_max`` present) it is
  ``max(size_max, footprint_tolerance * 2 pi footprint_scale^2 * ln(max(R / T,
  1)))``, the area where a Gaussian of height R exceeds T, and ``size`` is
  compared with it in that dtype; otherwise it is ``size_max`` and the
  comparison is between integers. NaN stays NaN, so a blob with a NaN
  eccentricity or peakedness, or a NaN response under the footprint cap, is
  dropped.

Items are blobs. Elementwise, no host sync. The reference and both kernels
compute in the dtype of the float inputs (float32 or float64). On CUDA the
reference divides by the threshold as torch does by a host scalar, through
its float reciprocal; the Triton kernel does the same, and the Rust kernel
divides, as torch does on the CPU.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    size_min: int = 2
    size_max: int = 30
    eccentricity_max: float = 5.0
    peakedness_min: float = 1.2
    #: the largest matched-filter scale (pixels); None: no footprint cap
    footprint_scale: Optional[float] = None
    #: the matched-filter threshold T; None or <= 0: no footprint cap
    threshold: Optional[float] = None
    footprint_tolerance: float = 4.0


class Out(NamedTuple):
    keep: "Tensor"
    cap: "Tensor"


class Constants(NamedTuple):
    """What the kernels take of ``Params``, as host scalars."""

    footprint: bool
    #: ``size >= size_lo`` and ``size <= size_hi`` for integer sizes, as torch
    #: compares with ``size_min`` and with ``full_like(size, size_max)``
    size_lo: int
    size_hi: int
    eccentricity_max: float
    peakedness_min: float
    threshold: float
    #: footprint_tolerance * 2 pi footprint_scale^2, in float64
    footprint_c: float


def refusal(size, eccentricity, peakedness, response_max) -> Optional[str]:
    """Why the kernels cannot take these inputs (dtype or gradients), or None."""
    import torch

    floats = [t for t in (eccentricity, peakedness, response_max) if t is not None]
    if size.dtype not in (torch.int32, torch.int64):
        return f"size of {size.dtype}: the kernels take int32 or int64"
    if eccentricity.dtype not in (torch.float32, torch.float64):
        return f"{eccentricity.dtype}: the kernels compute in float32 or float64"
    if any(t.dtype != eccentricity.dtype for t in floats):
        return "eccentricity, peakedness and response_max of different dtypes"
    if any(t.requires_grad for t in floats):
        return "the statistics need gradients"
    return None


def check(params: Params) -> None:
    """Raise ValueError for parameters the cuts do not take."""
    if params.size_min < 1:
        raise ValueError("size_min must be >= 1")
    if params.footprint_tolerance <= 0:
        raise ValueError("footprint_tolerance must be positive")


def footprint_on(params: Params, has_response: bool) -> bool:
    return (
        params.footprint_scale is not None
        and params.threshold is not None
        and params.threshold > 0
        and has_response
    )


def constants(params: Params, has_response: bool) -> Constants:
    check(params)
    foot = footprint_on(params, has_response)
    tol, scale = params.footprint_tolerance, params.footprint_scale
    return Constants(
        footprint=foot,
        size_lo=math.ceil(params.size_min),
        size_hi=int(params.size_max),
        eccentricity_max=float(params.eccentricity_max),
        peakedness_min=float(params.peakedness_min),
        threshold=float(params.threshold) if foot else 1.0,
        # the reference's left-to-right product in float64
        footprint_c=(tol * 2.0 * math.pi * scale * scale) if foot else 0.0,
    )


STEP = Step(
    "filter_blobs",
    reference="probixi.steps.filter_blobs.reference:filter_blobs",
    backends={"triton": "probixi.steps.filter_blobs.triton", "rust": "probixi.steps.filter_blobs.rust"},
    items="blobs",
    item_args=("size", "eccentricity", "peakedness", "response_max"),
    compare=dict(keep=Exact(), cap=Close()),
)
