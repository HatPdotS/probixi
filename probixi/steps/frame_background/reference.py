from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from . import Out, Params, check, params_of


def deviance_z(x: Tensor, mean: Tensor, read: Tensor, gain: float) -> Tensor:
    """Signed deviance residual of ``x`` under the shifted Poisson with ``mean``
    and variance ``read + gain * mean`` (radial_frame.deviance_z)."""
    off = read / gain
    lam = ((mean + off) / gain).clamp_min(1e-6)
    n = ((x + off) / gain).clamp_min(0.0)
    t = torch.where(n > 0, n * torch.log(n / lam), torch.zeros_like(n)) - (n - lam)
    return torch.sign(n - lam) * (2.0 * t.clamp_min(0.0)).sqrt()


def _box_sum(x: Tensor, r: int) -> Tensor:
    # (2r+1)^2 box sums of x (..., H, W), zero outside: two 1-D average pools
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    k = 2 * r + 1
    y = F.avg_pool2d(y, (k, 1), stride=1, padding=(r, 0), count_include_pad=True)
    y = F.avg_pool2d(y, (1, k), stride=1, padding=(0, r), count_include_pad=True)
    return (y * float(k * k)).reshape(shape)


def _annulus(x: Tensor, inner: int, outer: int) -> Tensor:
    # sums over inner < |offset|_inf <= outer: box(outer) - box(inner)
    return _box_sum(x, outer) - _box_sum(x, inner)


def frame_background(
    x: Tensor,
    s: Tensor,
    read: Tensor,
    gain: float,
    bins: Tensor,
    n_bins: int,
    cap: Tensor,
    good: Tensor,
    ring_info: Tensor,
    weight: Tensor,
    reference_profile: Tensor,
    valid_mask: Tensor,
    constants: Params = Params(),
) -> Out:
    check(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask)
    p = params_of(constants)
    dtype, device = x.dtype, x.device
    B, P = x.shape
    H, W = valid_mask.shape
    nb = int(n_bins)
    G = float(gain)
    s, read, cap, weight = (t.to(dtype) for t in (s, read, cap, weight))
    bins = bins.long()
    w = valid_mask.reshape(-1)
    vf = w.to(dtype)

    # 1. the frame's ring profile: the clipped ring mean, then Fisher steps
    flat = (bins[None, :] + nb * torch.arange(B, device=device)[:, None]).flatten()

    def ring_sum(v: Tensor) -> Tensor:
        out = torch.zeros(B * nb, dtype=dtype, device=device)
        return out.index_add_(0, flat, v.flatten()).view(B, nb)

    keep = vf * (x < cap).to(dtype)
    prof = ring_sum(x * keep) / ring_sum(s * keep).clamp_min(1e-12)
    for _ in range(p.frame_steps):
        mean = s * prof[:, bins]
        var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
        d = deviance_z(x, mean, read, G)
        wgt = vf * torch.where(d > p.huber_k, p.huber_k / d.clamp_min(1e-12), 1.0)
        num = ring_sum(wgt * s * (x - mean) / var)
        den = ring_sum(wgt * s * s / var)
        prof = prof + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)

    # 2. a ring without enough pixels takes the reference shape at the frame's level
    ref = reference_profile.to(prof)
    info = ring_info.to(prof) * good
    level = (prof * info).sum(1) / (ref * info).sum().clamp_min(1e-30)
    prof = torch.where(good, prof, ref * level[:, None])

    # 3. the prior and its variance
    prior = s * prof[:, bins]
    var = (read + G * prior.clamp_min(0.0)).clamp_min(1e-12)

    # 4. the local evidence: the clipped residual's mean over the annulus
    if B and P:
        m = valid_mask.to(dtype)
        e = (x - prior).view(B, H, W)
        sd = var.sqrt().view(B, H, W)
        clipped = torch.minimum(e, p.clip_k * sd) * m
        count = _annulus(m[None, None], p.local_inner, p.local_outer)[0, 0].clamp_min(1.0)
        ell = _annulus(clipped, p.local_inner, p.local_outer) / count
        mean = prior + weight * ell.flatten(1)
    else:
        mean = prior.clone()

    # 5. the level's Poisson uncertainty
    photons = (prior * w).sum(1) / G if G > 0 else torch.zeros_like(level)
    sigma = torch.where(photons > 0, level / photons.clamp_min(1e-30).sqrt(), 0.0)
    return Out(mean, var, prof, level, sigma)
