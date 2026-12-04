"""fit_pass: one batch of frames' share of one pass of the file fit.

``fit_pass(x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map,
last, constants) -> Out(profile, sums, lone, local, rho)``

The per-batch body of ``FrameRadialNoise.fit_radial`` (pass 1 of the batched
pipeline, probixi/peakfinding/noise/radial_frame.py): under the file model of
this pass (``s``, ``read``, ``gain``), each frame's ring profile and the
per-pixel sums the pass adds up over the file. The driver adds the outputs of
every batch into its float64 totals; the step itself is pure.

For frame ``f`` and pixel ``p`` of ring ``b = bins[p]``:

1. ``R_f`` (``profile``): seeded by the clipped ring mean, ``sum(x keep) /
   max(sum(s keep), 1e-12)`` over the ring's pixels with ``fitmask`` and ``x <
   cap`` (``keep``), then ``ring_steps`` Fisher steps of the quasi-likelihood
   with mean ``s R_f(b)`` and variance ``max(read + G max(s R_f(b), 0),
   1e-12)``, each pixel weighted by ``fitmask`` and a one-sided Huber weight
   ``min(1, huber_k / d)`` on its deviance residual ``d``
   (``radial_frame.deviance_z``): ``R_f += num / den`` where ``den > 0``.
   That is ``FrameRadialNoise._ring_fit`` and frame_background's ring fit.
2. Under the final profile: ``mean = s R_f(b)``, ``var``, ``d``, the weight
   ``wgt = fitmask min(1, huber_k / d)`` and the residual ``e = x - mean``.
3. In the last pass only (``last``): the Bragg pixels, ``d fitmask > bragg_k``
   with the mean of the 8 valid neighbours' ``d fitmask`` above
   ``bragg_neighbour_k``, grown by one pixel (3x3 max pool), get weight 0;
   ``lone`` counts the frames where ``d fitmask > hot_k`` off that mask.
4. ``sums`` (7, Px), over the batch's frames: ``wgt R e / var``,
   ``wgt R R / var``, ``wgt``, ``wgt e e``, ``wgt mean``, ``wgt x``,
   ``wgt x x``, each product formed left to right (``R = R_f(b)``).
5. In the last pass, with ``sd = sqrt(var)``: ``local`` (3, Px), over the
   frames, the sums of ``ell``, ``ell^2`` and ``ell_var``: the residual clipped
   above at ``clip_k sd`` and masked by ``valid_mask``, averaged over the box
   annulus ``local_inner < |offset|_inf <= local_outer`` (zero-padded sums,
   box(outer) - box(inner)), ``ell`` its mean and ``ell_var`` the variance of
   that mean (``FrameRadialNoise._local``); and ``rho`` (4, 4): for the
   neighbour offsets (0, 1), (1, 0), (1, 1), (1, -1), with ``z = clamp(e / sd,
   -rho_clip, rho_clip)`` where ``wgt >= 1`` (0 elsewhere) and a pair counted
   where both pixels have ``wgt >= 1`` and lie on one panel (``panel_map``
   equal and >= 0): the sums of ``za zb``, ``za^2``, ``zb^2`` and the pair count.

Arguments (Px = H W pixels, flattened row-major):

- ``x`` (B, Px) float32 or float64: the frames, cleaned. Everything is
  computed in its dtype; ``s``, ``read`` and ``cap`` are converted to it.
- ``s``, ``read``, ``cap`` (Px,): response, read variance (ADU^2), the clip
  ceiling of the ring seed.
- ``fitmask`` (Px,) bool: the pixels the fit uses.
- ``bins`` (Px,) int64 in [0, n_bins); ``n_bins`` (int).
- ``gain`` (float): ADU per photon, a Python number (no sync).
- ``valid_mask`` (H, W) bool: the detector's valid pixels (the local mask and
  the Bragg test's neighbour weights).
- ``panel_map`` (H, W) integer: each pixel's panel, -1 for none (``rho``).
- ``last`` (bool): the last pass of the fit.
- ``constants``: :class:`Params`, or a mapping by the module constants' names.

Out: ``profile`` (B, n_bins), ``sums`` (7, Px), and in the last pass ``lone``
(Px,), ``local`` (3, Px) and ``rho`` (4, 4), empty otherwise; all in the
dtype of ``x``.

Items are frames; admission is all or none. The reference is the former loop
body of ``fit_radial``. The Triton backend forms every per-pixel term with the
reference's operations in its order (no fused multiply-adds, IEEE division and
square root); the ring sums and the sums over frames are added in another
order. Its Bragg mask, local terms and neighbour correlations are the
reference's torch code on the kernel's maps.

Tolerances (docs/design/step-backends.md §9): ``profile``, ``sums``,
``local`` and ``rho`` Close; ``lone`` counts are Ties (a frame's residual at
``hot_k``, or a pixel at the Bragg test's thresholds).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, NamedTuple, Union

from .._capture import Close
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Params(NamedTuple):
    #: Fisher steps of each frame's ring profile in the fit (radial_frame.RING_STEPS)
    ring_steps: int = 2
    #: one-sided Huber weight on the deviance residual (HUBER_K)
    huber_k: float = 4.0
    #: a lone value above this many sigma counts towards a hot pixel (HOT_K)
    hot_k: float = 6.0
    #: Bragg: the pixel above BRAGG_K, its 8 neighbours above BRAGG_NEIGHBOUR_K on average
    bragg_k: float = 3.0
    bragg_neighbour_k: float = 1.0
    #: the local evidence's clip, in sigma (CLIP_K)
    clip_k: float = 5.0
    #: the neighbour correlations' clip, in sigma (RHO_CLIP)
    rho_clip: float = 4.0
    #: the local annulus (LOCAL_INNER, LOCAL_OUTER)
    local_inner: int = 4
    local_outer: int = 9


#: the module constants' names (radial_frame) for each field
RECORDED = dict(
    ring_steps="RING_STEPS",
    huber_k="HUBER_K",
    hot_k="HOT_K",
    bragg_k="BRAGG_K",
    bragg_neighbour_k="BRAGG_NEIGHBOUR_K",
    clip_k="CLIP_K",
    rho_clip="RHO_CLIP",
    local_inner="LOCAL_INNER",
    local_outer="LOCAL_OUTER",
)

#: the neighbour offsets of ``rho``, in its order
OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def params_of(constants: Union[Params, Mapping, None]) -> Params:
    """``constants`` as :class:`Params`: a Params, a mapping by the recorded
    upper-case names (or by the field names), or None for the defaults."""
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
    if p.ring_steps < 0 or p.local_inner < 0 or p.local_outer < 0:
        raise ValueError(f"ring_steps, local_inner and local_outer must be >= 0: {p}")
    return p


class Out(NamedTuple):
    profile: "Tensor"
    sums: "Tensor"
    lone: "Tensor"
    local: "Tensor"
    rho: "Tensor"


def check(x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map, last) -> None:
    """Raise ValueError unless shapes, devices and types fit the step (host
    metadata only)."""
    import torch

    if x.ndim != 2:
        raise ValueError(f"x must be (B, Px), not {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"x must be floating point, not {x.dtype}")
    if isinstance(gain, torch.Tensor) or isinstance(n_bins, torch.Tensor) or isinstance(last, torch.Tensor):
        raise ValueError("gain, n_bins and last are Python values (a tensor would need a sync)")
    if valid_mask.ndim != 2 or tuple(panel_map.shape) != tuple(valid_mask.shape):
        raise ValueError(f"valid_mask and panel_map must be one (H, W): {tuple(valid_mask.shape)}, "
                         f"{tuple(panel_map.shape)}")
    P = x.shape[1]
    H, W = valid_mask.shape
    if H * W != P:
        raise ValueError(f"valid_mask {tuple(valid_mask.shape)} has {H * W} pixels, x has {P}")
    for name, t in (("s", s), ("read", read), ("cap", cap), ("fitmask", fitmask), ("bins", bins)):
        if tuple(t.shape) != (P,):
            raise ValueError(f"{name} must be ({P},), not {tuple(t.shape)}")
    if fitmask.dtype != torch.bool or valid_mask.dtype != torch.bool:
        raise ValueError("fitmask and valid_mask must be bool")
    if bins.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"bins must be int64, not {bins.dtype}")
    for name, t in (("s", s), ("read", read), ("cap", cap), ("fitmask", fitmask), ("bins", bins),
                    ("valid_mask", valid_mask), ("panel_map", panel_map)):
        if t.device != x.device:
            raise ValueError(f"{name} is on {t.device}, x on {x.device}")


STEP = Step(
    "fit_pass",
    reference="probixi.steps.fit_pass.reference:fit_pass",
    backends={"triton": "probixi.steps.fit_pass.triton"},
    items="frames",
    item_args=("x",),
    compare=dict(profile=Close(), sums=Close(), lone=Close(), local=Close(), rho=Close()),
)
