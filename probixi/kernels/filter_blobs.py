"""filter_blobs on CUDA (probixi/steps/filter_blobs): one blob per lane.

The arithmetic follows torch's CUDA reference operation by operation, in the
dtype of the statistics (float32 or float64): the response times the
reciprocal of the threshold (torch divides by a host scalar that way, the
reciprocal in that dtype), the clamp at 1 keeping NaN, libdevice's log, the
product with the footprint constant cast to that dtype, and the maximum with
``size_max`` keeping NaN. Host floats reach the kernel as the integers of
their bits in that dtype, since Triton passes Python floats as float32 only.
Every size runs: one program per BLOCK blobs, int64 offsets, no host sync.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 1024


@triton.jit
def _float(bits, F64: tl.constexpr):
    # a host float, passed as the signed integer of its bits
    if F64:
        x = bits.to(tl.int64).to(tl.float64, bitcast=True)
    else:
        x = bits.to(tl.int32).to(tl.float32, bitcast=True)
    return x


@triton.jit(do_not_specialize=["N", "size_lo", "size_hi", "ecc_bits", "peak_bits", "inv_bits", "c_bits"])
def filter_blobs_kernel(
    SIZE,
    ECC,
    PEAK,
    RESP,
    KEEP,
    CAP,
    N,
    size_lo,
    size_hi,
    ecc_bits,
    peak_bits,
    inv_bits,
    c_bits,
    FOOT: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = i < N
    sz = tl.load(SIZE + i, mask=live, other=0).to(tl.int64)
    e = tl.load(ECC + i, mask=live, other=0.0)
    p = tl.load(PEAK + i, mask=live, other=0.0)
    lo = size_lo.to(tl.int64)
    hi = size_hi.to(tl.int64)
    hi_f = hi.to(ECC.dtype.element_ty)
    if FOOT:
        r = tl.load(RESP + i, mask=live, other=1.0)
        ratio = r * _float(inv_bits, F64)
        ratio = tl.where(ratio < 1.0, 1.0, ratio)  # clamp_min(1), NaN stays NaN
        fp = _float(c_bits, F64) * libdevice.log(ratio)
        cap = tl.where((fp > hi_f) | (fp != fp), fp, hi_f)  # torch.maximum keeps NaN
        size_ok = sz.to(ECC.dtype.element_ty) <= cap
    else:
        cap = tl.zeros([BLOCK], dtype=ECC.dtype.element_ty) + hi_f
        size_ok = sz <= hi
    keep = (sz >= lo) & size_ok & (e <= _float(ecc_bits, F64)) & (p >= _float(peak_bits, F64))
    tl.store(KEEP + i, keep.to(tl.uint8), mask=live)
    tl.store(CAP + i, cap, mask=live)


def _bits(value: float, f64: bool) -> int:
    # value rounded to the dtype as torch casts a host scalar, as a signed integer
    with np.errstate(over="ignore"):
        if f64:
            return int(np.array(value, dtype=np.float64).view(np.int64))
        return int(np.array(value, dtype=np.float32).view(np.int32))


def _reciprocal(threshold: float, f64: bool) -> float:
    # torch on CUDA: x / s for a host scalar s is x * (1 / s), 1 / s in x's dtype
    with np.errstate(over="ignore", divide="ignore"):
        if f64:
            return float(np.float64(1.0) / np.float64(threshold))
        return float(np.float32(1.0) / np.float32(threshold))


def filter_blobs(size, eccentricity, peakedness, response_max, k):
    """size (n,) int32 or int64, eccentricity, peakedness and response_max
    (n,) or None of one float dtype on one CUDA device, and the step's
    ``Constants`` -> keep (n,) bool, cap (n,) in that dtype."""
    shape, device, dtype = size.shape, size.device, eccentricity.dtype
    n = size.numel()
    keep = torch.empty(n, dtype=torch.uint8, device=device)
    cap = torch.empty(n, dtype=dtype, device=device)
    if n:
        f64 = dtype == torch.float64
        flat = [t.reshape(-1).contiguous() for t in (size, eccentricity, peakedness)]
        resp = response_max.reshape(-1).contiguous() if k.footprint else flat[1]
        with torch.cuda.device(device):
            filter_blobs_kernel[(triton.cdiv(n, BLOCK),)](
                *flat,
                resp,
                keep,
                cap,
                n,
                k.size_lo,
                k.size_hi,
                _bits(k.eccentricity_max, f64),
                _bits(k.peakedness_min, f64),
                _bits(_reciprocal(k.threshold, f64), f64),
                _bits(k.footprint_c, f64),
                FOOT=k.footprint,
                F64=f64,
                BLOCK=BLOCK,
                enable_fp_fusion=False,
            )
    return keep.view(torch.bool).reshape(shape), cap.reshape(shape)
