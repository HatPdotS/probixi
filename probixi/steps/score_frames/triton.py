"""score_frames on CUDA: the stack in three passes.

1. ``pixels``, one program per block of a frame's pixels: ``var_eff``,
   ``excess``, ``z`` and ``log_bf``, stored (the outputs).
2. ``vertical``, one program per tile over every frame: the bank's filters
   down the rows on ``where(mask, z, 0)`` (zero-padded) and the smoothing down
   the rows on ``(log_bf + prior) mask`` (reflected), into a scratch stack.
3. ``horizontal``, one program per tile over every frame: the same along the
   columns, then each response over ``sqrt(max(den, 1e-12))`` and its scale,
   the maximum over the bank, and the posterior. The denominators and the mask
   are read once per tile, not once per frame.

The member kernels' arithmetic throughout: IEEE division and square root,
their fused multiply-adds in the filter sums (explicit here, so nothing else
fuses), libdevice's ``exp`` in the sigmoid, as torch's. Constants go in one
device tensor of the frames' dtype (cached per parameters), so a float64 stack
gets float64 constants and nothing copies to the host. Offsets of frames are
int64; a frame's own offsets fit int32.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, Params

DEVICE = "cuda"

#: block of the per-pixel pass; tiles (rows x columns) of the filter passes
BLOCK = 1024
VBH, VBW = 8, 128
HBH, HBW = 4, 128
#: bank kernels the fused passes hold
MAX_BANK = 3


def accepts(frames, mean, var, mask, kernel, den, bank=(), bank_den=None, params: Params = Params()) -> Accept:
    if frames.dtype not in (torch.float32, torch.float64):
        return Accept.none(f"{frames.dtype}: the kernels compute in float32 or float64")
    if mask.dtype != torch.bool:
        return Accept.none(f"a {mask.dtype} mask: the kernels take a bool mask")
    if len(bank) > MAX_BANK:
        return Accept.none(f"{len(bank)} bank kernels: the fused passes hold at most {MAX_BANK}")
    tensors = [frames, mean, var, mask, kernel, den, *bank] + ([bank_den] if bank_den is not None else [])
    if any(t.requires_grad for t in tensors):
        return Accept.none("an input needs gradients")
    if frames.device.index != torch.cuda.current_device():
        return Accept.none("not on the current CUDA device")
    if any(t.device != frames.device for t in tensors):
        return Accept.none("inputs on different devices")
    return Accept.all()


_kernels = None
_consts: dict = {}


def _build():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def div(a, b, F64: tl.constexpr):
        if F64:
            r = a / b  # IEEE in float64
        else:
            r = tl.div_rn(a, b)
        return r

    @triton.jit
    def sqrt(a, F64: tl.constexpr):
        if F64:
            r = tl.sqrt(a)  # IEEE in float64
        else:
            r = tl.sqrt_rn(a)
        return r

    @triton.jit
    def reflect(i, n, period):
        # i reflected into 0..n-1 without repeating the edge, repeatedly;
        # period = max(2n - 2, 1), so n = 1 maps everything to 0 (smooth_logits)
        j = i % period
        j = tl.where(j < 0, j + period, j)
        return tl.where(j < n, j, period - j)

    @triton.jit
    def pixels(F, MEAN, VAR, M, C, EXCESS, Z, BF, VEFF, P, F64: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(1).to(tl.int64)
        p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        inside = p < P
        i = b * P + p
        vs2 = tl.load(C + 0)
        neg_logk = tl.load(C + 1)
        factor = tl.load(C + 2)
        floor = tl.load(C + 4)
        f = tl.load(F + i, inside, 0.0)
        mu = tl.load(MEAN + i, inside, 0.0)
        v = tl.load(VAR + i, inside, 0.0) * vs2
        v = tl.where(v < floor, floor, v)  # clamp_min: NaN stays NaN
        m = tl.load(M + p, inside, 0)
        excess = f - mu
        z = div(excess, sqrt(v, F64), F64)
        raw = neg_logk + ((0.5 * z) * z) * factor
        bf = tl.where(m & (f > mu), raw, 0.0)
        tl.store(EXCESS + i, excess, inside)
        tl.store(Z + i, z, inside)
        tl.store(BF + i, bf, inside)
        tl.store(VEFF + i, v, inside)

    @triton.jit
    def vertical(
        Z, BF, M, C, A0, A1, A2, AP, T0, T1, T2, TP, B, H, W, HW, PERIOD_H, TILES_W,
        NK: tl.constexpr, R0: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr, RMAX: tl.constexpr,
        RP: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        # T_k[b, r, c] = sum_d a_k[d] zm[b, r + d, c] (zero outside the frame),
        # TP[b, r, c] = sum_d ap[d] (log_bf + prior) m at row reflect(r + d)
        t = tl.program_id(0)
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        prior = tl.load(C + 3)
        for b in range(0, B):
            frame = b.to(tl.int64) * HW
            s0 = tl.zeros((BH, BW), dtype=T0.dtype.element_ty)
            s1 = tl.zeros((BH, BW), dtype=T0.dtype.element_ty)
            s2 = tl.zeros((BH, BW), dtype=T0.dtype.element_ty)
            sp = tl.zeros((BH, BW), dtype=T0.dtype.element_ty)
            if NK > 0:
                for d in tl.static_range(-RMAX, RMAX + 1):
                    rr = rows + d
                    ok = inside & (rr >= 0) & (rr < H)
                    z = tl.load(Z + frame + rr * W + cols, ok, 0.0)
                    m = tl.load(M + rr * W + cols, ok, 0)
                    v = tl.where(m, z, 0.0)
                    if (d >= -R0) & (d <= R0):
                        s0 = tl.fma(tl.load(A0 + d + R0), v, s0)
                    if NK > 1:
                        if (d >= -R1) & (d <= R1):
                            s1 = tl.fma(tl.load(A1 + d + R1), v, s1)
                    if NK > 2:
                        if (d >= -R2) & (d <= R2):
                            s2 = tl.fma(tl.load(A2 + d + R2), v, s2)
            for d in tl.static_range(-RP, RP + 1):
                rr = reflect(rows + d, H, PERIOD_H)
                lb = tl.load(BF + frame + rr * W + cols, inside, 0.0)
                m = tl.load(M + rr * W + cols, inside, 0)
                x = (lb + prior) * m.to(lb.dtype)
                sp = tl.fma(tl.load(AP + d + RP), x, sp)
            out = frame + rows * W + cols
            if NK > 0:
                tl.store(T0 + out, s0, inside)
            if NK > 1:
                tl.store(T1 + out, s1, inside)
            if NK > 2:
                tl.store(T2 + out, s2, inside)
            tl.store(TP + out, sp, inside)

    @triton.jit
    def horizontal(
        T0, T1, T2, TP, A0, A1, A2, AP, D0, D1, D2, DP, M, C, MF, POST, B, H, W, HW, PERIOD_W, TILES_W,
        NK: tl.constexpr, R0: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr, RMAX: tl.constexpr,
        RP: tl.constexpr, F64: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    ):
        t = tl.program_id(0)
        rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
        cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
        inside = (rows < H) & (cols < W)
        pix = rows * W + cols
        floor = tl.load(C + 4)
        # the frame-independent terms, once per tile
        m = tl.load(M + pix, inside, 0)
        dp = tl.load(DP + pix, inside, 1.0)
        q0 = tl.load(D0 + pix, inside, 1.0)
        q1 = q0
        q2 = q0
        sc0 = tl.load(C + 5)
        sc1 = sc0
        sc2 = sc0
        if NK > 0:
            q0 = sqrt(tl.where(q0 < floor, floor, q0), F64)
        if NK > 1:
            q1 = tl.load(D1 + pix, inside, 1.0)
            q1 = sqrt(tl.where(q1 < floor, floor, q1), F64)
            sc1 = tl.load(C + 6)
        if NK > 2:
            q2 = tl.load(D2 + pix, inside, 1.0)
            q2 = sqrt(tl.where(q2 < floor, floor, q2), F64)
            sc2 = tl.load(C + 7)
        for b in range(0, B):
            frame = b.to(tl.int64) * HW
            s0 = tl.zeros((BH, BW), dtype=TP.dtype.element_ty)
            s1 = tl.zeros((BH, BW), dtype=TP.dtype.element_ty)
            s2 = tl.zeros((BH, BW), dtype=TP.dtype.element_ty)
            sp = tl.zeros((BH, BW), dtype=TP.dtype.element_ty)
            if NK > 0:
                for d in tl.static_range(-RMAX, RMAX + 1):
                    cc = cols + d
                    ok = inside & (cc >= 0) & (cc < W)
                    at = frame + rows * W + cc
                    if (d >= -R0) & (d <= R0):
                        s0 = tl.fma(tl.load(A0 + d + R0), tl.load(T0 + at, ok, 0.0), s0)
                    if NK > 1:
                        if (d >= -R1) & (d <= R1):
                            s1 = tl.fma(tl.load(A1 + d + R1), tl.load(T1 + at, ok, 0.0), s1)
                    if NK > 2:
                        if (d >= -R2) & (d <= R2):
                            s2 = tl.fma(tl.load(A2 + d + R2), tl.load(T2 + at, ok, 0.0), s2)
            for d in tl.static_range(-RP, RP + 1):
                cc = reflect(cols + d, W, PERIOD_W)
                sp = tl.fma(tl.load(AP + d + RP), tl.load(TP + frame + rows * W + cc, inside, 0.0), sp)
            out = frame + pix
            if NK > 0:
                mf = div(div(s0, q0, F64), sc0, F64)
                if NK > 1:
                    mf = tl.maximum(mf, div(div(s1, q1, F64), sc1, F64), propagate_nan=tl.PropagateNan.ALL)
                if NK > 2:
                    mf = tl.maximum(mf, div(div(s2, q2, F64), sc2, F64), propagate_nan=tl.PropagateNan.ALL)
                tl.store(MF + out, mf, inside)
            logit = div(sp, dp, F64)
            post = div(1.0, 1.0 + libdevice.exp(-logit), F64)
            tl.store(POST + out, tl.where(m, post, 0.0), inside)

    return triton.cdiv, pixels, vertical, horizontal


def constants(params: Params, dtype: torch.dtype, device: torch.device) -> Tensor:
    """``[var_scale2, -log kappa, 1 - 1/kappa^2, log_prior_odds, 1e-12,
    scale_0, scale_1, scale_2]`` on the device in ``dtype`` (cached)."""
    import math

    key = (params, dtype, device)
    c = _consts.get(key)
    if c is None:
        k = params.kappa
        scales = list(params.mf_scales) + [1.0] * (MAX_BANK - len(params.mf_scales))
        values = [params.var_scale2, -math.log(k), 1.0 - 1.0 / (k * k), params.log_prior_odds, 1e-12, *scales]
        if len(_consts) > 32:
            _consts.clear()
        c = _consts[key] = torch.tensor(values, dtype=dtype, device=device)
    return c


def run(frames, mean, var, mask, kernel, den, bank=(), bank_den=None, params: Params = Params()) -> Out:
    from ..matched_filter.reference import taps as mf_taps
    from ..smooth_logits.reference import taps as smooth_taps
    from .reference import check

    global _kernels
    if bank_den is None:
        bank_den = frames.new_empty((0, *frames.shape[-2:]))
    check(frames, mean, var, mask, kernel, den, bank, bank_den, params)
    B, H, W = frames.shape
    dtype = frames.dtype
    f = frames.contiguous()
    mu = mean.to(dtype).contiguous()
    v = var.to(dtype).contiguous()
    excess, z, log_bf, var_eff, posterior = (torch.empty_like(f) for _ in range(5))
    nk = len(bank)
    mf = torch.empty_like(f) if nk else f.new_empty((0,))
    if f.numel() == 0:
        return Out(excess, z, log_bf, posterior, var_eff, mf)
    if _kernels is None:
        _kernels = _build()
    cdiv, pixels, vertical, horizontal = _kernels
    f64 = dtype == torch.float64
    c = constants(params, dtype, f.device)
    m = mask.contiguous()
    P = H * W
    pixels[(cdiv(P, BLOCK), B)](f, mu, v, m, c, excess, z, log_bf, var_eff, P, F64=f64, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)

    a = [mf_taps(k, f).contiguous() for k in bank]
    ap = smooth_taps(kernel, f).contiguous()
    radii = [t.numel() // 2 for t in a]
    rk = radii + [0] * (MAX_BANK - nk)
    dens = [d.contiguous() for d in bank_den.to(dtype).unbind(0)]
    dp = den.to(dtype).contiguous()
    scratch = torch.empty((nk + 1, B, H, W), dtype=dtype, device=f.device)
    ts = list(scratch.unbind(0))
    tp = ts.pop()
    pad = MAX_BANK - nk
    a_args = a + [ap] * pad
    t_args = ts + [tp] * pad
    d_args = dens + [dp] * pad
    shape = dict(NK=nk, R0=rk[0], R1=rk[1], R2=rk[2], RMAX=max(radii, default=0), RP=ap.numel() // 2)

    tiles_w = cdiv(W, VBW)
    vertical[(cdiv(H, VBH) * tiles_w,)](
        z, log_bf, m, c, *a_args, ap, *t_args, tp, B, H, W, P, max(2 * H - 2, 1), tiles_w,
        **shape, BH=VBH, BW=VBW, num_warps=4, enable_fp_fusion=False,
    )
    tiles_w = cdiv(W, HBW)
    horizontal[(cdiv(H, HBH) * tiles_w,)](
        *t_args, tp, *a_args, ap, *d_args, dp, m, c, mf if nk else posterior, posterior,
        B, H, W, P, max(2 * W - 2, 1), tiles_w, **shape, F64=f64, BH=HBH, BW=HBW, num_warps=4, enable_fp_fusion=False,
    )
    return Out(excess, z, log_bf, posterior, var_eff, mf)
