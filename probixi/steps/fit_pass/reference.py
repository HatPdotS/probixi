from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..frame_background.reference import _box_sum, deviance_z
from . import OFFSETS, Out, Params, check, params_of


def ring_fit(x: Tensor, s: Tensor, read: Tensor, cap: Tensor, valid: Tensor, bins: Tensor, n_bins: int,
             G: float, iters: int, huber_k: float):
    """Each frame's ring profile and, under it, the mean, variance, deviance
    residual and weight of every pixel (FrameRadialNoise._ring_fit)."""
    B = x.shape[0]
    flat = (bins[None, :] + n_bins * torch.arange(B, device=x.device)[:, None]).flatten()
    vf = valid.to(x.dtype)

    def ring_sum(v: Tensor) -> Tensor:
        out = torch.zeros(B * n_bins, dtype=x.dtype, device=x.device)
        return out.index_add_(0, flat, v.flatten()).view(B, n_bins)

    keep = vf * (x < cap).to(x.dtype)
    prof = ring_sum(x * keep) / ring_sum(s * keep).clamp_min(1e-12)
    for _ in range(iters):
        mean = s * prof[:, bins]
        var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
        d = deviance_z(x, mean, read, G)
        wgt = vf * torch.where(d > huber_k, huber_k / d.clamp_min(1e-12), 1.0)
        num = ring_sum(wgt * s * (x - mean) / var)
        den = ring_sum(wgt * s * s / var)
        prof = prof + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)
    mean = s * prof[:, bins]
    var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
    d = deviance_z(x, mean, read, G)
    wgt = vf * torch.where(d > huber_k, huber_k / d.clamp_min(1e-12), 1.0)
    return prof, mean, var, d, wgt


def _ring3(like: Tensor) -> Tensor:
    k = torch.ones(1, 1, 3, 3, dtype=like.dtype, device=like.device)
    k[0, 0, 1, 1] = 0.0
    return k


def bragg_mask(z: Tensor, w: Tensor, bragg_k: float, neighbour_k: float) -> Tensor:
    """Coherent excess grown by one pixel (radial_frame._bragg): z (B, H, W) above
    ``bragg_k`` with the mean of its valid neighbours (w (H, W) 0/1) above
    ``neighbour_k``, then a 3x3 max pool."""
    k = _ring3(z)
    num = F.conv2d((z * w).unsqueeze(1), k, padding=1).squeeze(1)
    den = F.conv2d(w[None, None], k, padding=1)[0, 0]
    core = (z > bragg_k) & (num / den.clamp_min(1.0) > neighbour_k)
    return F.max_pool2d(core.unsqueeze(1).to(z), 3, stride=1, padding=1).squeeze(1) > 0


def local_of(clipped: Tensor, m: Tensor, inner: int, outer: int) -> tuple[Tensor, Tensor]:
    """The clipped residual's mean over the annulus and the variance of that mean
    (FrameRadialNoise._local): clipped (B, H, W), m (H, W) the mask as a float."""
    st = torch.stack([clipped, clipped * clipped])
    sums = _box_sum(st, outer) - _box_sum(st, inner)
    mm = m[None, None]
    count = (_box_sum(mm, outer) - _box_sum(mm, inner))[0, 0].clamp_min(1.0)
    mean = sums[0] / count
    var = (sums[1] / count - mean * mean).clamp_min(0.0)
    return mean, var / count


def correlations(z: Tensor, ok: Tensor, pid: Tensor) -> Tensor:
    """(4, 4): per neighbour offset the sums of za zb, za^2, zb^2 over the pairs
    with both pixels ok on one panel, and the pair count; z, ok (B, H, W)."""
    H, W = z.shape[-2:]
    rows = []
    for dy, dx in OFFSETS:
        ya, yb = slice(0, H - dy), slice(dy, H)
        xa = slice(max(0, -dx), W - max(0, dx))
        xb = slice(max(0, dx), W - max(0, -dx))
        pair = ok[:, ya, xa] & ok[:, yb, xb]
        pair &= (pid[ya, xa] == pid[yb, xb]) & (pid[ya, xa] >= 0)
        za, zb = z[:, ya, xa], z[:, yb, xb]
        rows.append(torch.stack([(za * zb * pair).sum(), (za * za * pair).sum(), (zb * zb * pair).sum(),
                                 pair.sum()]).to(z.dtype))
    return torch.stack(rows)


def fit_pass(
    x: Tensor,
    s: Tensor,
    read: Tensor,
    cap: Tensor,
    fitmask: Tensor,
    bins: Tensor,
    n_bins: int,
    gain: float,
    valid_mask: Tensor,
    panel_map: Tensor,
    last: bool,
    constants: Params = Params(),
) -> Out:
    check(x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map, last)
    p = params_of(constants)
    dtype = x.dtype
    B, P = x.shape
    H, W = valid_mask.shape
    s, read, cap = (t.to(dtype) for t in (s, read, cap))
    bins = bins.long()
    prof, mean, var, d, wgt = ring_fit(x, s, read, cap, fitmask, bins, int(n_bins), float(gain),
                                       p.ring_steps, p.huber_k)
    rb = prof[:, bins]
    e = x - mean
    empty = x.new_zeros(0)
    lone = local = rho = empty
    if last:
        d3 = (d * fitmask).view(B, H, W)
        bragg = bragg_mask(d3, valid_mask.to(dtype), p.bragg_k, p.bragg_neighbour_k)
        lone = ((d3 > p.hot_k) & ~bragg).flatten(1).to(dtype).sum(0)
        wgt = wgt * (~bragg).flatten(1).to(dtype)
    sums = torch.stack([
        (wgt * rb * e / var).sum(0),
        (wgt * rb * rb / var).sum(0),
        wgt.sum(0),
        (wgt * e * e).sum(0),
        (wgt * mean).sum(0),
        (wgt * x).sum(0),
        (wgt * x * x).sum(0),
    ])
    if last:
        sd = var.sqrt()
        m = valid_mask.to(dtype)
        clipped = torch.minimum(e.view(B, H, W), p.clip_k * sd.view(B, H, W)) * m
        ell, ell_var = local_of(clipped, m, p.local_inner, p.local_outer)
        local = torch.stack([ell.flatten(1).sum(0), (ell * ell).flatten(1).sum(0), ell_var.flatten(1).sum(0)])
        z = ((e / sd).clamp(-p.rho_clip, p.rho_clip) * (wgt >= 1.0)).view(B, H, W)
        rho = correlations(z, (wgt >= 1.0).view(B, H, W), panel_map)
    return Out(prof, sums, lone, local, rho)
