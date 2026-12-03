"""frame_background: each frame's background under the file's radial model.

``frame_background(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight,
reference_profile, valid_mask, constants) -> Out(mean, var, profile, level, sigma)``

The per-frame model of the batched pipeline (``FrameRadialNoise._frame_models``,
probixi/peakfinding/noise/radial_frame.py): the file's fit (``FileModel``) is
fixed, and each frame gets its own ring profile ``R_f`` and local correction.
For a pixel ``p`` of ring ``b = bins[p]`` on frame ``f``:

1. ``R_f`` seeded by the clipped ring mean, ``sum(x keep) / max(sum(s keep),
   1e-12)`` over the ring's valid pixels below ``cap`` (``keep``), then
   ``frame_steps`` Fisher steps of the quasi-likelihood with mean ``s R_f(b)``
   and variance ``max(read + G max(s R_f(b), 0), 1e-12)``, each pixel weighted
   by ``valid`` and a one-sided Huber weight ``min(1, huber_k / d)`` on its
   deviance residual ``d`` (``radial_frame.deviance_z``): ``R_f += num / den``
   where ``den > 0``.
2. ``level = sum_b R_f(b) info(b) / max(sum_b ref(b) info(b), 1e-30)`` with
   ``info = ring_info * good``; a ring that is not ``good`` takes
   ``ref(b) level``. That is ``profile``.
3. ``prior = s profile[b]``, ``var = max(read + G max(prior, 0), 1e-12)``.
4. The residual ``e = x - prior`` clipped above at ``clip_k sqrt(var)`` and
   masked, ``c = min(e, clip_k sqrt(var)) valid``, averaged over the box
   annulus ``local_inner < |offset|_inf <= local_outer`` (sums zero-padded at
   the frame's border; box(outer) - box(inner), so an inner radius of 0 leaves
   out the pixel itself): ``ell = annulus(c) / max(annulus(valid), 1)``;
   ``mean = prior + weight ell``.
5. ``photons = sum_p prior valid / G`` (0 when ``G <= 0``);
   ``sigma = level / sqrt(max(photons, 1e-30))`` where ``photons > 0``, else 0.

Arguments (Px = H W pixels, flattened row-major; n_bins rings):

- ``x`` (B, Px) float32 or float64: the frames. Everything is computed in
  its dtype; ``s``, ``read``, ``cap``, ``weight``, ``ring_info`` and
  ``reference_profile`` are converted to it.
- ``s``, ``read``, ``cap``, ``weight`` (Px,): response, read variance (ADU^2),
  the clip ceiling of the ring seed, the local evidence's weight.
- ``gain`` (float): ADU per photon, a Python number (no tensor: no sync).
- ``bins`` (Px,) int64 in [0, n_bins): each pixel's ring. Out of range is an
  error in the reference; the kernels leave such pixels out of every ring
  and give them a profile of 0.
- ``n_bins`` (int), ``good`` (n_bins,) bool, ``ring_info`` (n_bins,),
  ``reference_profile`` (n_bins,).
- ``valid_mask`` (H, W) bool.
- ``constants``: :class:`Params`, or a mapping with the module constants'
  names as recorded (``FRAME_STEPS``, ``HUBER_K``, ``CLIP_K``, ``LOCAL_INNER``,
  ``LOCAL_OUTER``; others such as ``RING_STEPS`` are ignored).

Out: ``mean``, ``var`` (B, Px); ``profile`` (B, n_bins); ``level``, ``sigma``
(B,), all in the dtype of ``x``.

Items are frames; admission is all or none (a kernel takes every size). The
reference is the module's former torch code (box sums by two 1-D average
pools, ring sums by ``index_add_``). The kernels form every per-pixel term
with the reference's operations in its order (no fused multiply-adds, IEEE
division and square root), so only the order of the sums differs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, NamedTuple, Union

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: Fisher steps of each frame's ring profile (radial_frame.FRAME_STEPS)
    frame_steps: int = 1
    #: one-sided Huber weight on the deviance residual (HUBER_K)
    huber_k: float = 4.0
    #: the local evidence's clip, in sigma (CLIP_K)
    clip_k: float = 5.0
    #: half-width of the inner box left out of the local annulus (LOCAL_INNER)
    local_inner: int = 4
    #: half-width of the outer box (LOCAL_OUTER)
    local_outer: int = 9


#: the recorded constants' names (bench/capture/capture.py) for each field
RECORDED = dict(
    frame_steps="FRAME_STEPS",
    huber_k="HUBER_K",
    clip_k="CLIP_K",
    local_inner="LOCAL_INNER",
    local_outer="LOCAL_OUTER",
)


def params_of(constants: Union[Params, Mapping, None]) -> Params:
    """``constants`` as :class:`Params`: a Params, a mapping by the recorded
    upper-case names (or by the field names), or None for the defaults.
    Raises ValueError for a negative step count or radius."""
    if constants is None:
        p = Params()
    elif isinstance(constants, Params):
        p = constants
    elif isinstance(constants, Mapping):
        default = Params()
        p = Params(
            *(
                type(getattr(default, f))(constants.get(RECORDED[f], constants.get(f, getattr(default, f))))
                for f in Params._fields
            )
        )
    else:
        p = Params(*constants)
    if p.frame_steps < 0 or p.local_inner < 0 or p.local_outer < 0:
        raise ValueError(f"frame_steps, local_inner and local_outer must be >= 0: {p}")
    return p


class Out(NamedTuple):
    mean: "Tensor"
    var: "Tensor"
    profile: "Tensor"
    level: "Tensor"
    sigma: "Tensor"


def check(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask) -> None:
    """Raise ValueError unless shapes, devices and types fit the step (host
    metadata only)."""
    import torch

    if x.ndim != 2:
        raise ValueError(f"x must be (B, Px), not {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"x must be floating point, not {x.dtype}")
    if isinstance(gain, torch.Tensor) or isinstance(n_bins, torch.Tensor):
        raise ValueError("gain and n_bins are Python numbers (a tensor would need a sync)")
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask must be (H, W), not {tuple(valid_mask.shape)}")
    P = x.shape[1]
    H, W = valid_mask.shape
    if H * W != P:
        raise ValueError(f"valid_mask {tuple(valid_mask.shape)} has {H * W} pixels, x has {P}")
    for name, t in (("s", s), ("read", read), ("cap", cap), ("weight", weight), ("bins", bins)):
        if tuple(t.shape) != (P,):
            raise ValueError(f"{name} must be ({P},), not {tuple(t.shape)}")
    for name, t in (("good", good), ("ring_info", ring_info), ("reference_profile", reference_profile)):
        if tuple(t.shape) != (int(n_bins),):
            raise ValueError(f"{name} must be ({int(n_bins)},), not {tuple(t.shape)}")
    if bins.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"bins must be int64, not {bins.dtype}")
    for name, t in (
        ("s", s), ("read", read), ("cap", cap), ("weight", weight), ("bins", bins), ("good", good),
        ("ring_info", ring_info), ("reference_profile", reference_profile), ("valid_mask", valid_mask),
    ):
        if t.device != x.device:
            raise ValueError(f"{name} is on {t.device}, x on {x.device}")


STEP = Step(
    "frame_background",
    reference="probixi.steps.frame_background.reference:frame_background",
    backends={
        "triton": "probixi.steps.frame_background.triton",
        "rust": "probixi.steps.frame_background.rust",
    },
    items="frames",
    item_args=("x",),
    compare=dict(mean=Close(), var=Close(), profile=Close(), level=Close(), sigma=Close()),
)
