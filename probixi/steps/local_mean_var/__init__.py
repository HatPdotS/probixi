"""local_mean_var: masked mean and variance of the residual over a square annulus.

``local_mean_var(residual, mask, count, clip_hi, params) -> Out(mean, var)``

The local-background correction of the peak finder (``PeakFinder._effective_background``,
docs/overview/method.md): with the box annulus ``A_p = {q : inner < |q - p|_inf <= outer}``,
the clipped residual ``r = min(residual, clip_hi)`` and the valid pixels ``m``,

    mean = sum_A(r m) / count,    var = max(sum_A(r^2 m) / count - mean^2, 0),

each box sum zero-padded at the frame's border.

- ``residual`` (B, H, W), or (H, W) for one frame: frame minus background,
  float32 or float64. Everything is computed in its dtype.
- ``mask`` (H, W): valid pixels (bool, or weights), the same for every frame.
- ``count`` (H, W) or None: the annulus' valid-pixel count, ``annulus_count``
  (a setup step per mask). None counts ``mask`` here: ``max(sum_A m, 1)``.
  A given count is used as it is (converted to the residual's dtype).
- ``clip_hi`` broadcastable to ``residual`` (the pipeline's (H, W)
  ``5 sqrt(var0)``) or None for no clip. ``min`` propagates NaN, as
  ``torch.minimum`` does.
- ``params.inner``, ``params.outer``: half-widths of the inner and outer box
  (4 and 9 in the pipeline). As in the function this step replaces, an inner
  radius below 1 subtracts nothing (the annulus is then the whole outer box,
  its centre included), and an outer radius below 1 is the centre pixel.
- ``mean``, ``var``: the shape and dtype of ``residual``.

Items are frames; admission is all or none (a kernel takes every size). The
reference sums each box separably, down the rows and then along the columns,
adding the shifted rows (columns) in order of offset; not with ``conv2d``,
whose float32 result on CUDA depends on cuDNN's TF32 flag. The kernels add the
same terms in the same order (no fused multiply-adds, IEEE division), so in
float32 they round as the reference does, also in ``E[r^2] - mean^2`` where
the mean is large against the spread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: half-width of the inner box left out (< 1: nothing is left out)
    inner: int = 4
    #: half-width of the outer box (< 1: the centre pixel)
    outer: int = 9


class Out(NamedTuple):
    mean: "Tensor"
    var: "Tensor"


def radii(params: Params) -> tuple[int, int]:
    """``(outer, inner)`` as the kernels take them: the outer box's half-width
    (at least 0) and the inner box's (-1 for no inner box)."""
    outer, inner = int(params.outer), int(params.inner)
    return max(outer, 0), (inner if inner >= 1 else -1)


STEP = Step(
    "local_mean_var",
    reference="probixi.steps.local_mean_var.reference:local_mean_var",
    backends={
        "triton": "probixi.steps.local_mean_var.triton",
        "rust": "probixi.steps.local_mean_var.rust",
    },
    items="frames",
    compare=dict(mean=Close(), var=Close()),
)
