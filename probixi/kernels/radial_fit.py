"""Triton kernels of the batch fit's per-pixel pass (FrameRadialNoise.fit_radial).

Each pass of the fit over a batch of frames is, per frame, the ring profile
(the kernels ``ring_sums`` and ``ring_update`` of frame_background, with the fit
mask as ``valid``) and then, per pixel, sums over the batch's frames:

- ``fit_dev`` (last pass only, before the Bragg mask): ``d * fitmask`` per frame,
  the deviance residual under the profile, which the Bragg test reads.
- ``fit_sums``: one program per block of pixels, a loop over the frames. Per
  pixel the mean ``s R(b)``, variance, deviance residual, Huber weight and
  residual ``e``, then the seven sums of the Fisher step and the moments
  (``num``, ``den``, ``w``, ``ee``, ``mu``, ``x``, ``xx``), added in float32 over
  the batch's frames in order and stored (7, P). In the last pass the Bragg
  pixels are weighted out, the lone hot values counted, and the maps the
  spatial terms read are written: the residual clipped at ``CLIP_K`` sigma
  (masked), and the correlation residual ``z`` with its mask (weight >= 1).

Every per-pixel term is formed with the reference's operations in its order
(``enable_fp_fusion=False``, IEEE division and square root), so only the order
of the sums over the batch differs. A program owns its pixels: no atomics.
Float32 only (the fit runs in float32).
"""

from __future__ import annotations

import triton
import triton.language as tl

from .frame_background import _cmin, _deviance


@triton.jit
def fit_dev(
    X, S, READ, BINS, VALID, PROF, DMAP,
    P, NB, BLOCKS, F0, G, K,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    f = F0 + pid // BLOCKS
    offs = (pid % BLOCKS) * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    x = tl.load(X + f * P + offs, mask=inside, other=0.0)
    s = tl.load(S + offs, mask=inside, other=0.0)
    read = tl.load(READ + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(tl.float32)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    mean = s * tl.load(PROF + f * NB + b, mask=ok, other=0.0)
    d = _deviance(x, mean, read, G, False)
    tl.store(DMAP + f * P + offs, d * vf, mask=inside)


@triton.jit
def fit_sums(
    X, S, READ, BINS, VALID, MASK, PROF, BRAGG, SUMS, LONE, CLIP, Z, OK,  # SUMS (7, P), LONE (P,): float32
    B, P, NB, G, K, HOT_K, CLIP_K, RHO_CLIP,
    LAST: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    s = tl.load(S + offs, mask=inside, other=0.0)
    read = tl.load(READ + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(tl.float32)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    zero = tl.zeros((BLOCK,), dtype=tl.float32)
    a_num, a_den, a_w, a_ee, a_mu, a_x, a_xx, lone = zero, zero, zero, zero, zero, zero, zero, zero
    if LAST:
        m = tl.load(MASK + offs, mask=inside, other=0).to(tl.float32)
    for f in range(0, B):
        at = f * P + offs
        x = tl.load(X + at, mask=inside, other=0.0)
        rb = tl.load(PROF + f * NB + b, mask=ok, other=0.0)
        mean = s * rb
        var = _cmin(read + G * _cmin(mean, 0.0), 1e-12)
        d = _deviance(x, mean, read, G, False)
        wgt = vf * tl.where(d > K, tl.div_rn(K, _cmin(d, 1e-12)), 1.0)
        e = x - mean
        if LAST:
            clear = tl.load(BRAGG + at, mask=inside, other=1) == 0
            lone += tl.where(((d * vf) > HOT_K) & clear, 1.0, 0.0)
            wgt = wgt * clear.to(tl.float32)
        a_num += tl.div_rn(wgt * rb * e, var)
        a_den += tl.div_rn(wgt * rb * rb, var)
        a_w += wgt
        a_ee += wgt * e * e
        a_mu += wgt * mean
        a_x += wgt * x
        a_xx += wgt * x * x
        if LAST:
            sd = tl.sqrt_rn(var)
            lim = CLIP_K * sd
            c = tl.where(e > lim, lim, e)  # torch.minimum: NaN in either gives NaN
            c = tl.where(lim != lim, lim, c)
            tl.store(CLIP + at, c * m, mask=inside)
            heavy = wgt >= 1.0
            z = tl.div_rn(e, sd)
            z = tl.where(z < -RHO_CLIP, -RHO_CLIP, z)  # torch.clamp: NaN passes
            z = tl.where(z > RHO_CLIP, RHO_CLIP, z)
            tl.store(Z + at, z * heavy.to(tl.float32), mask=inside)
            tl.store(OK + at, heavy.to(tl.int8), mask=inside)
    tl.store(SUMS + offs, a_num, mask=inside)
    tl.store(SUMS + P + offs, a_den, mask=inside)
    tl.store(SUMS + 2 * P + offs, a_w, mask=inside)
    tl.store(SUMS + 3 * P + offs, a_ee, mask=inside)
    tl.store(SUMS + 4 * P + offs, a_mu, mask=inside)
    tl.store(SUMS + 5 * P + offs, a_x, mask=inside)
    tl.store(SUMS + 6 * P + offs, a_xx, mask=inside)
    if LAST:
        tl.store(LONE + offs, lone, mask=inside)
