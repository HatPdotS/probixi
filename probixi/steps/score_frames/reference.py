from __future__ import annotations

import math

import torch
from torch import Tensor

from . import Out, Params


def check(frames: Tensor, mean: Tensor, var: Tensor, mask: Tensor, kernel: Tensor, den: Tensor, bank, bank_den: Tensor, params: Params) -> None:
    """Raise ValueError unless the shapes fit the step (host metadata only)."""
    if frames.ndim != 3:
        raise ValueError(f"frames must be (B, H, W), not {tuple(frames.shape)}")
    if tuple(mean.shape) != tuple(frames.shape) or tuple(var.shape) != tuple(frames.shape):
        raise ValueError(f"mean {tuple(mean.shape)} and var {tuple(var.shape)} must be {tuple(frames.shape)}")
    hw = tuple(frames.shape[-2:])
    if tuple(mask.shape) != hw or tuple(den.shape) != hw:
        raise ValueError(f"mask {tuple(mask.shape)} and den {tuple(den.shape)} must be {hw}")
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 != 1:
        raise ValueError(f"kernel must be (k, k) with k odd, not {tuple(kernel.shape)}")
    n = len(bank)
    if tuple(bank_den.shape) != (n, *hw):
        raise ValueError(f"bank_den {tuple(bank_den.shape)} must be {(n, *hw)}")
    if len(params.mf_scales) != n:
        raise ValueError(f"{len(params.mf_scales)} mf_scales for {n} bank kernels")
    for k in bank:
        if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 != 1:
            raise ValueError(f"bank kernels must be (k, k) with k odd, not {tuple(k.shape)}")


def pixel_maps(frames: Tensor, mean: Tensor, var: Tensor, mask: Tensor, params: Params):
    """``excess, z, log_bf, var_eff``: the former per-frame torch code."""
    var_eff = (var * params.var_scale2).clamp_min(1e-12)
    excess = frames - mean
    z = excess / var_eff.sqrt()
    kappa = params.kappa
    raw = -math.log(kappa) + 0.5 * z * z * (1.0 - 1.0 / (kappa * kappa))
    log_bf = torch.where(mask & (frames > mean), raw, 0.0)
    return excess, z, log_bf, var_eff


def score_frames(
    frames: Tensor,
    mean: Tensor,
    var: Tensor,
    mask: Tensor,
    kernel: Tensor,
    den: Tensor,
    bank: tuple = (),
    bank_den: Tensor = None,
    params: Params = Params(),
) -> Out:
    from ..matched_filter import STEP as MATCHED_FILTER
    from ..matched_filter import Params as MatchedFilterParams
    from ..smooth_logits import STEP as SMOOTH_LOGITS

    if bank_den is None:
        bank_den = frames.new_empty((0, *frames.shape[-2:]))
    check(frames, mean, var, mask, kernel, den, bank, bank_den, params)
    excess, z, log_bf, var_eff = pixel_maps(frames, mean, var, mask, params)
    logits = log_bf + params.log_prior_odds
    smoothed = SMOOTH_LOGITS(logits, kernel, mask=mask, den=den).smoothed
    posterior = torch.where(mask, torch.sigmoid(smoothed), 0.0)
    mf = None
    if bank:
        zm = torch.where(mask, z, torch.zeros_like(z))
        for k, d, s in zip(bank, bank_den.unbind(0), params.mf_scales):
            t = MATCHED_FILTER(zm, k, mask, d, MatchedFilterParams(s)).T
            mf = t if mf is None else torch.maximum(mf, t)
    else:
        mf = frames.new_empty((0,))
    return Out(excess, z, log_bf, posterior, var_eff, mf)
