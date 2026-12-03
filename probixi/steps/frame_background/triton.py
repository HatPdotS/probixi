"""frame_background on CUDA (probixi/kernels/frame_background.py).

Every size runs: launches are split so no grid exceeds 2^31 - 1 programs, and
the per-pixel scratch (the clipped residual and its two row sums) is held for
at most ``WORK`` pixels of frames at a time (one frame at least). Nothing is
read back to the host.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params, check, params_of

DEVICE = "cuda"

#: pixels per program of the per-pixel passes, rings per step of the ring passes
BLOCK, RB = 1024, 1024
#: tile of one program of the box sums: rows x columns
BH, BW = 4, 128
MAX_PROGRAMS = 2**31 - 1
#: pixels per scratch map (three maps): frames are processed in chunks of this size
WORK = 2**25
#: pre-add runs of equal ring ids within a block before the atomics
AGGREGATE = True


def accepts(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask,
            constants: Params = Params()) -> Accept:
    if x.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{x.dtype}: the kernel computes in float32 or float64")
    tensors = (x, s, read, cap, ring_info, weight, reference_profile)
    if any(t.requires_grad for t in tensors):
        return Accept.none("an input needs gradients")
    return Accept.all()


def _pair(value: float) -> tuple[float, float]:
    # a float64 as two float32 (Triton's float arguments): hi + lo
    hi = float(np.float32(value))
    return hi, float(np.float32(value - hi))


def _frames(per_frame: int, limit: int) -> int:
    # frames per launch: at most `limit` programs, one frame at least
    return max(1, limit // max(per_frame, 1))


def run(x: Tensor, s: Tensor, read: Tensor, gain: float, bins: Tensor, n_bins: int, cap: Tensor,
        good: Tensor, ring_info: Tensor, weight: Tensor, reference_profile: Tensor, valid_mask: Tensor,
        constants: Params = Params()) -> Out:
    check(x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile, valid_mask)
    p = params_of(constants)
    dtype, dev = x.dtype, x.device
    B, P = x.shape
    H, W = valid_mask.shape
    NB = int(n_bins)
    G = float(gain)
    mean = torch.empty((B, P), dtype=dtype, device=dev)
    var = torch.empty((B, P), dtype=dtype, device=dev)
    profile = torch.empty((B, NB), dtype=dtype, device=dev)
    level = torch.empty((B,), dtype=dtype, device=dev)
    sigma = torch.empty((B,), dtype=dtype, device=dev)
    if B == 0:
        return Out(mean, var, profile, level, sigma)

    from triton import cdiv

    from ...kernels import frame_background as k

    f64 = dtype == torch.float64
    opts = dict(num_warps=4, enable_fp_fusion=False)
    g_hi, g_lo = _pair(G)
    k_hi, k_lo = _pair(p.huber_k)
    c_hi, c_lo = _pair(p.clip_k)
    ro, ri = int(p.local_outer), int(p.local_inner)
    R = max(ro, ri)
    with torch.cuda.device(dev):
        x = x.contiguous()
        s, read, cap, weight = (t.to(dtype).contiguous() for t in (s, read, cap, weight))
        bins = bins.to(torch.int64).contiguous()
        valid = valid_mask.reshape(-1).contiguous().view(torch.uint8)
        good8 = good.to(torch.bool).contiguous().view(torch.uint8)
        rinfo = ring_info.to(dtype).contiguous()
        ref = reference_profile.to(dtype).contiguous()

        # 1-2. the ring profile: seed, then Fisher steps
        blocks = cdiv(P, BLOCK)
        prof = torch.empty((B, NB), dtype=dtype, device=dev)
        for mode in [0] + [1] * p.frame_steps:
            sums = torch.zeros((B, 2, NB), dtype=dtype, device=dev)
            if blocks and NB:
                per = _frames(blocks, MAX_PROGRAMS)
                for f0 in range(0, B, per):
                    n = min(per, B - f0)
                    k.ring_sums[(n * blocks,)](
                        x, s, read, cap, bins, valid, prof, sums, P, NB, blocks, f0,
                        g_hi, g_lo, k_hi, k_lo, MODE=mode, F64=f64, AGG=AGGREGATE, BLOCK=BLOCK, **opts,
                    )
            total = B * NB
            if total:
                k.ring_update[(cdiv(total, BLOCK),)](sums, prof, NB, total, MODE=mode, F64=f64, BLOCK=BLOCK, **opts)

        # 3. level and the profile with the reference shape where rings are not good
        k.ring_final[(B,)](prof, rinfo, good8, ref, profile, level, NB, F64=f64, RB=RB, **opts)

        # 4. prior, variance, and the local evidence, a chunk of frames at a time
        part = torch.zeros((B, max(blocks, 1)), dtype=dtype, device=dev)
        if P:
            tiles_w = cdiv(W, BW)
            tiles = cdiv(H, BH) * tiles_w
            m = valid_mask.to(dtype).contiguous()
            vo = torch.empty((1, H, W), dtype=dtype, device=dev)
            vi = torch.empty_like(vo)
            count = torch.empty((H, W), dtype=dtype, device=dev)
            box = dict(BH=BH, BW=BW, **opts)
            k.vertical[(tiles,)](m, vo, vi, H, W, tiles_w, tiles, ro, ri, R, **box)
            k.horizontal[(tiles,)](vo, vi, count, count, count, H, W, tiles_w, tiles, 0, ro, ri, R,
                                   TO_COUNT=True, F64=f64, **box)
            per = min(_frames(P, WORK), _frames(blocks, MAX_PROGRAMS), _frames(tiles, MAX_PROGRAMS))
            n0 = min(per, B)
            clip = torch.empty((n0, P), dtype=dtype, device=dev)
            vo = torch.empty((n0, P), dtype=dtype, device=dev)
            vi = torch.empty_like(vo)
            for f0 in range(0, B, per):
                n = min(per, B - f0)
                k.pixels[(n * blocks,)](
                    x, s, read, bins, valid, profile, mean, var, clip, part, P, NB, blocks, f0,
                    g_hi, g_lo, c_hi, c_lo, F64=f64, BLOCK=BLOCK, **opts,
                )
                k.vertical[(n * tiles,)](clip, vo, vi, H, W, tiles_w, tiles, ro, ri, R, **box)
                k.horizontal[(n * tiles,)](vo, vi, count, mean, weight, H, W, tiles_w, tiles, f0, ro, ri, R,
                                           TO_COUNT=False, F64=f64, **box)

        # 5. photons and sigma
        k.finish[(B,)](part, level, sigma, part.shape[1], g_hi, g_lo, HAS_GAIN=G > 0, F64=f64, RB=RB, **opts)
    return Out(mean, var, profile, level, sigma)
