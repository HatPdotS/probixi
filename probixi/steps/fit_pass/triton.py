"""fit_pass on CUDA: the ring profiles by frame_background's ring kernels (the fit
mask as ``valid``), the per-pixel terms and the sums over frames by
probixi/kernels/radial_fit.py; in the last pass the Bragg mask, the local terms
and the neighbour correlations are the reference's torch code on the kernels'
maps (the deviance residual, the clipped residual, z and its mask).

Every size runs: launches are split so no grid exceeds 2^31 - 1 programs.
Float32 only (the fit runs in float32); nothing is read back to the host.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, check, params_of
from .reference import bragg_mask, correlations, local_of

DEVICE = "cuda"
BLOCK = 1024
MAX_PROGRAMS = 2**31 - 1


def accepts(x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map, last,
            constants: Params = Params()) -> Accept:
    if x.dtype != torch.float32:
        return Accept.none(f"{x.dtype}: the kernels compute in float32")
    if any(t.requires_grad for t in (x, s, read, cap)):
        return Accept.none("an input needs gradients")
    return Accept.all()


def _per_launch(blocks: int) -> int:
    # frames per launch of a (frame, block) grid
    return max(1, MAX_PROGRAMS // max(blocks, 1))


def run(x: Tensor, s: Tensor, read: Tensor, cap: Tensor, fitmask: Tensor, bins: Tensor, n_bins: int,
        gain: float, valid_mask: Tensor, panel_map: Tensor, last: bool, constants: Params = Params()) -> Out:
    check(x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map, last)
    p = params_of(constants)
    dtype, dev = x.dtype, x.device
    B, P = x.shape
    H, W = valid_mask.shape
    NB, G = int(n_bins), float(gain)
    empty = x.new_zeros(0)
    profile = torch.zeros((B, NB), dtype=dtype, device=dev)
    if B == 0 or P == 0:
        # sums over no frames (or no pixels): zeros, as the reference's
        z = x.new_zeros
        return Out(profile, z((7, P)), z((P,)) if last else empty, z((3, P)) if last else empty,
                   z((4, 4)) if last else empty)
    sums = torch.empty((7, P), dtype=dtype, device=dev)
    lone = torch.empty((P,), dtype=dtype, device=dev) if last else empty

    from triton import cdiv

    from ...kernels import frame_background as fk
    from ...kernels import radial_fit as rk

    opts = dict(num_warps=4, enable_fp_fusion=False)
    with torch.cuda.device(dev):
        x = x.contiguous()
        s, read, cap = (t.to(dtype).contiguous() for t in (s, read, cap))
        bins = bins.to(torch.int64).contiguous()
        valid8 = fitmask.contiguous().view(torch.uint8)
        mask8 = valid_mask.reshape(-1).contiguous().view(torch.uint8)
        blocks = cdiv(P, BLOCK)
        per = _per_launch(blocks)

        # 1. each frame's ring profile: the seed, then the Fisher steps
        for mode in [0] + [1] * p.ring_steps:
            ring = torch.zeros((B, 2, NB), dtype=dtype, device=dev)
            if NB:
                for f0 in range(0, B, per):
                    n = min(per, B - f0)
                    fk.ring_sums[(n * blocks,)](
                        x, s, read, cap, bins, valid8, profile, ring, P, NB, blocks, f0,
                        G, 0.0, p.huber_k, 0.0, MODE=mode, F64=False, AGG=True, BLOCK=BLOCK, **opts,
                    )
                fk.ring_update[(cdiv(B * NB, BLOCK),)](ring, profile, NB, B * NB, MODE=mode, F64=False,
                                                       BLOCK=BLOCK, **opts)

        consts = (B, P, NB, G, p.huber_k, p.hot_k, p.clip_k, p.rho_clip)
        if not last:
            # 2. the sums over frames (the maps are not written)
            rk.fit_sums[(blocks,)](x, s, read, bins, valid8, mask8, profile, mask8, sums, sums, x, x, x,
                                   *consts, LAST=False, BLOCK=BLOCK, **opts)
            return Out(profile, sums, empty, empty, empty)

        # 3. the Bragg mask from the deviance residual, then the sums and the maps
        d3 = torch.empty_like(x)
        for f0 in range(0, B, per):
            n = min(per, B - f0)
            rk.fit_dev[(n * blocks,)](x, s, read, bins, valid8, profile, d3, P, NB, blocks, f0, G, p.huber_k,
                                      BLOCK=BLOCK, **opts)
        bragg = bragg_mask(d3.view(B, H, W), valid_mask.to(dtype), p.bragg_k, p.bragg_neighbour_k)
        del d3
        clipped, z = torch.empty_like(x), torch.empty_like(x)
        ok = torch.empty((B, P), dtype=torch.int8, device=dev)
        rk.fit_sums[(blocks,)](x, s, read, bins, valid8, mask8, profile, bragg.contiguous().view(torch.uint8),
                               sums, lone, clipped, z, ok, *consts, LAST=True, BLOCK=BLOCK, **opts)
        ell, ell_var = local_of(clipped.view(B, H, W), valid_mask.to(dtype), p.local_inner, p.local_outer)
        local = torch.stack([ell.flatten(1).sum(0), (ell * ell).flatten(1).sum(0), ell_var.flatten(1).sum(0)])
        rho = correlations(z.view(B, H, W), ok.view(B, H, W).bool(), panel_map)
    return Out(profile, sums, lone, local, rho)
