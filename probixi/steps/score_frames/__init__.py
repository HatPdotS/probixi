"""score_frames: a stack of frames scored under their per-frame backgrounds.

``score_frames(frames, mean, var, mask, kernel, den, bank, bank_den, params)
-> Out(excess, z, log_bf, posterior, var_eff, mf_max)``

A composite step (docs/design/step-backends.md §5): the peak finder's scoring
under the batched pipeline's per-frame noise model, which today runs as
``PeakFinder.prepare`` (the matched-filter bank on the stack) and
``PeakFinder.score`` (the per-pixel maps, one frame at a time). Its reference
is that composition: the per-pixel torch code and the member steps
``smooth_logits`` and ``matched_filter`` (one call per bank kernel), each
dispatched as usual. So under the ``reference`` policy it is the members'
references chained, and under ``auto`` on a device without a fused backend
the members unfused, as before. Members: ``pixel_score`` (the torch code
below), ``smooth_logits``, ``matched_filter`` x bank, ``max``.

For each frame ``b`` and pixel, in the dtype of ``frames``:

1. ``var_eff = max(var * params.var_scale2, 1e-12)`` (a NaN stays NaN),
   ``excess = frames - mean``, ``z = excess / sqrt(var_eff)``.
2. ``log_bf = -log(kappa) + ((0.5 z) z) (1 - 1 / kappa^2)`` where ``mask`` and
   ``frames > mean``, else 0: the log Bayes factor of N(0, kappa^2) against
   N(0, 1) on upward pixels.
3. ``posterior = sigmoid(smooth_logits(log_bf + log_prior_odds, kernel, mask,
   den))`` where ``mask``, else 0.
4. ``mf_max``: the maximum over the bank of ``matched_filter(where(mask, z, 0),
   bank[k], mask, bank_den[k], scale=params.mf_scales[k])``; an empty tensor
   for an empty bank.

Each product and sum is formed in that order, as the former code did.

Arguments:

- ``frames``, ``mean``, ``var`` (B, H, W) float32 or float64: the cleaned
  frames and their background models (``FrameRadialNoise.prepare``), the
  variance before the calibrated scale.
- ``mask`` (H, W) bool: the valid pixels, the same for every frame.
- ``kernel`` (k, k) and ``den`` (H, W): the posterior's smoothing kernel and
  its normaliser (the step ``smooth_logits``).
- ``bank``: a tuple of (k, k) kernels, k odd, and ``bank_den`` (n, H, W) their
  denominators (the step ``matched_filter``; ``mask_constants`` gives both
  denominators).
- ``params``: :class:`Params`.

``mean_eff`` of the former maps is ``mean`` itself, so it is not an output.
Items are frames; admission is all or none.

The Triton backend runs the stack in three passes (the per-pixel maps, the
vertical filter passes, the horizontal ones with the maximum and the
posterior). It forms every value with the reference's operations in its order:
IEEE division and square root, the members' kernels' fused multiply-adds in the
filter sums, libdevice's ``exp`` in the sigmoid.

Tolerances (docs/design/step-backends.md §9): every field Close.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: the calibrated variance scale squared (``NoiseModel.var_scale ** 2``), 1 for none
    var_scale2: float = 1.0
    #: the peak model's width ratio (``PeakFinder.kappa``), > 1
    kappa: float = 10.0
    #: log prior odds of a peak pixel (``PeakFinder.log_prior_odds``)
    log_prior_odds: float = -6.906754778648554
    #: divisor of each bank kernel's response (``FrameRadialNoise.mf_scale``)
    mf_scales: tuple = ()


class Out(NamedTuple):
    excess: "Tensor"
    z: "Tensor"
    log_bf: "Tensor"
    posterior: "Tensor"
    var_eff: "Tensor"
    mf_max: "Tensor"


STEP = Step(
    "score_frames",
    reference="probixi.steps.score_frames.reference:score_frames",
    backends={"triton": "probixi.steps.score_frames.triton"},
    items="frames",
    item_args=("frames", "mean", "var"),
    compare=dict(
        excess=Close(), z=Close(), log_bf=Close(), posterior=Close(), var_eff=Close(), mf_max=Close()
    ),
)
