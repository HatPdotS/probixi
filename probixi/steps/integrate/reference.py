from __future__ import annotations

import torch
from torch import Tensor

from ...indexer.integrate import MIN_ANNULUS_PIXELS, _stamp_offsets
from .._ragged import Ragged
from . import Out, Params


def integrate(
    positions: Ragged,
    frame: Tensor,
    radii: Tensor,
    raw: Tensor,
    var: Tensor,
    mean: Tensor,
    valid: Tensor,
    params: Params = Params(),
) -> Out:
    # integrate_rings for every crystal at once: the same arithmetic per reflection
    pos = positions.values
    N = pos.shape[0]
    F, H, W = raw.shape
    dev, dt = raw.device, raw.dtype
    if N == 0:
        e = raw.new_empty(0)
        i = torch.empty(0, dtype=torch.long, device=dev)
        return Out(e, e, e, e, i, e, e, i, i)
    C = positions.offsets.numel() - 1
    counts = positions.offsets.diff()
    crystal = torch.repeat_interleave(torch.arange(C, device=dev), counts, output_size=N)
    local = torch.arange(N, device=dev) - positions.offsets[:-1][crystal]
    fid = frame.to(dev)[crystal]
    r_disk, r_in, r_out = (radii[:, k : k + 1].to(dt) for k in range(3))
    dr, dc, radius = _stamp_offsets(int(params.extent), dev)
    center = pos.round().long()
    rr = center[:, 0, None] + dr
    cc = center[:, 1, None] + dc
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    pix = rr.clamp(0, H - 1) * W + cc.clamp(0, W - 1)
    flat = fid[:, None] * (H * W) + pix
    ok &= valid.reshape(-1)[flat]
    pixels = raw.reshape(-1)[flat]
    bgmask = ok & (radius >= r_in**2) & (radius <= r_out**2)
    nb = bgmask.sum(1)
    background = torch.where(bgmask, pixels, 0).sum(1) / nb.clamp_min(1)
    net = pixels - background[:, None]
    bgvariance = torch.where(bgmask, net**2, 0).sum(1) / (nb - 1).clamp_min(1)
    disk = (radius <= r_disk**2).expand_as(ok)
    use = ok & disk
    # a pixel inside several disks of one crystal counts for its nearest centre only
    key = crystal[:, None] * (H * W) + pix
    unique, inverse = torch.unique(key.flatten(), return_inverse=True)
    inverse = inverse.reshape_as(key)
    distance = (rr - pos[:, 0, None]) ** 2 + (cc - pos[:, 1, None]) ** 2
    nearest = torch.full_like(unique, float("inf"), dtype=dt)
    nearest.scatter_reduce_(0, inverse.flatten(), torch.where(use, distance, float("inf")).flatten(), reduce="amin")
    wins = use & (distance <= nearest[inverse] + 1e-6)
    # ties between equidistant centres: the lower index within the crystal
    big = N
    lid = local[:, None].expand_as(key)
    owner = torch.full_like(unique, big)
    owner.scatter_reduce_(0, inverse.flatten(), torch.where(wins, lid, big).flatten(), reduce="amin")
    use = wins & (owner[inverse] == lid)
    n = use.sum(1)
    intensity = torch.where(use, net, 0).sum(1)
    adu = params.adu_per_photon
    totalvar = n * bgvariance * (1 + n / nb.clamp_min(1)) + intensity.clamp_min(0) * adu
    sigma = totalvar.clamp_min(1e-12).sqrt()
    model_var_sum = torch.where(use, var.reshape(-1)[flat], torch.zeros_like(pixels)).sum(1)
    n_bg = float(params.n_bg)
    model_var = model_var_sum * (1.0 + n / n_bg) if n_bg > 0 else model_var_sum
    fallback = (model_var + intensity.clamp_min(0) * adu).clamp_min(1e-12).sqrt()
    sigma = torch.where(nb >= MIN_ANNULUS_PIXELS, sigma, fallback)
    sigma = torch.where(n > 0, sigma, torch.zeros_like(sigma))
    peak = torch.where(use, net, float("-inf")).amax(1)
    peak = torch.where(torch.isfinite(peak), peak, 0)
    bg_model = torch.where(use, mean.reshape(-1)[flat], torch.zeros_like(pixels)).sum(1)
    bg_model_var = model_var_sum * n / n_bg if n_bg > 0 else torch.zeros_like(model_var_sum)
    n_total = disk.sum(1)
    n_masked = (disk & ~ok).sum(1)
    return Out(intensity, sigma, peak, background, n, bg_model, bg_model_var, n_total, n_masked)
