"""The Triton (CUDA) kernel of cap_peaks: one program per block of input rows.

Each program finds its rows' frames by a binary search over the offsets, ranks
the rows of frames over the cap among their frame (a row's rank counts the rows
of its frame with a larger intensity, NaN largest, plus the equal ones before
it), walking the frame in blocks of ``BLOCK_J``, and copies every kept row of
every field to its output slot. Frames within the cap keep their order and are
not ranked. Rows are copied as integers of their dtype's width, so any dtype
comes out bit for bit. No size is read on the device by the host, nothing is
too large: grids beyond ``MAX_GRID`` programs are launched in parts.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import Tensor

from .._dispatch import Accept
from .._ragged import Ragged
from . import FIELDS, Out, Params, out_offsets, selection

DEVICE = "cuda"

#: input rows per program
BLOCK = 128
#: rows of the frame compared per step of the ranking loop
BLOCK_J = 64
#: programs per launch
MAX_GRID = 1 << 30

#: the integer dtype rows are copied as, by element size
_WORDS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def accepts(
    positions: Ragged,
    intensities: Optional[Ragged] = None,
    sigmas: Optional[Ragged] = None,
    weights: Optional[Ragged] = None,
    peak_bg: Optional[Ragged] = None,
    peak_npix: Optional[Ragged] = None,
    peak_nmask: Optional[Ragged] = None,
    params: Params = Params(),
) -> Accept:
    fields = (positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask)
    present = [f for f in fields if isinstance(f, Ragged)]
    current = torch.cuda.current_device()
    for f in present:
        if f.values.device.type != "cuda" or f.values.device.index != current or f.offsets.device != f.values.device:
            return Accept.none("not on the current CUDA device")
        if f.values.requires_grad:
            return Accept.none("the peak arrays need gradients")
    if intensities is not None and not intensities.values.is_floating_point():
        return Accept.none(f"intensities of {intensities.values.dtype}: the kernel ranks floating-point intensities")
    return Accept.all()


@triton.jit
def _copy_rows(SRC, DST, w, row, dest, keep):
    # row and dest are int64 row indices; w words per row
    for c in range(w):
        v = tl.load(SRC + row * w + c, mask=keep)
        tl.store(DST + dest * w + c, v, mask=keep)


@triton.jit
def cap_kernel(
    OFF, OUT_OFF, KEY,
    S0, D0, w0, S1, D1, w1, S2, D2, w2, S3, D3, w3, S4, D4, w4, S5, D5, w5, S6, D6, w6,
    total, n_frames, n_steps, cap, first,
    HAS_KEY: tl.constexpr,
    H0: tl.constexpr, H1: tl.constexpr, H2: tl.constexpr, H3: tl.constexpr,
    H4: tl.constexpr, H5: tl.constexpr, H6: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid = first + tl.program_id(0).to(tl.int64)
    i = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = i < total
    ic = tl.where(live, i, total - 1)

    # the frame of each row: OFF[lo] <= i < OFF[lo + 1]
    lo = tl.zeros((BLOCK,), tl.int64)
    hi = tl.zeros((BLOCK,), tl.int64) + n_frames
    for _ in range(n_steps):
        mid = (lo + hi) // 2
        go = tl.load(OFF + mid) <= ic
        lo = tl.where(go, mid, lo)
        hi = tl.where(go, hi, mid)
    start = tl.load(OFF + lo)
    end = tl.load(OFF + lo + 1)
    ostart = tl.load(OUT_OFF + lo)

    rank = i - start  # frames within the cap, and without intensities: their order
    if HAS_KEY:
        need = live & ((end - start) > cap)
        x = tl.load(KEY + ic, mask=need, other=0.0)
        x_nan = x != x
        j_lo = tl.min(tl.where(need, start, total), axis=0)
        j_hi = tl.max(tl.where(need, end, 0), axis=0)
        above = tl.zeros((BLOCK,), tl.int64)
        for j0 in range(j_lo, j_hi, BLOCK_J):
            j = j0 + tl.arange(0, BLOCK_J).to(tl.int64)
            y = tl.load(KEY + j, mask=j < j_hi, other=0.0)
            y_nan = y != y
            yy, xx = y[None, :], x[:, None]
            larger = (yy > xx) | (y_nan[None, :] & ~x_nan[:, None])
            equal = (yy == xx) | (y_nan[None, :] & x_nan[:, None])
            jj = j[None, :]
            first_ = larger | (equal & (jj < i[:, None]))
            inside = (jj >= start[:, None]) & (jj < end[:, None])
            above += tl.sum((first_ & inside).to(tl.int32), axis=1).to(tl.int64)
        rank = tl.where(need, above, rank)

    keep = live & (rank < cap)
    dest = ostart + rank
    if H0:
        _copy_rows(S0, D0, w0, i, dest, keep)
    if H1:
        _copy_rows(S1, D1, w1, i, dest, keep)
    if H2:
        _copy_rows(S2, D2, w2, i, dest, keep)
    if H3:
        _copy_rows(S3, D3, w3, i, dest, keep)
    if H4:
        _copy_rows(S4, D4, w4, i, dest, keep)
    if H5:
        _copy_rows(S5, D5, w5, i, dest, keep)
    if H6:
        _copy_rows(S6, D6, w6, i, dest, keep)


def _words(t: Tensor, n: int) -> Tensor:
    # (n, ...) contiguous -> (n, w) integers of the element's width (a view);
    # wider elements (complex128) as several int64
    w = 1
    for d in t.shape[1:]:
        w *= d
    t = t.reshape(n, w)
    size = t.element_size()
    return t.view(_WORDS[size] if size in _WORDS else torch.int64)


def run(
    positions: Ragged,
    intensities: Optional[Ragged] = None,
    sigmas: Optional[Ragged] = None,
    weights: Optional[Ragged] = None,
    peak_bg: Optional[Ragged] = None,
    peak_npix: Optional[Ragged] = None,
    peak_nmask: Optional[Ragged] = None,
    params: Params = Params(),
) -> Out:
    fields = (positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask)
    sel = selection(fields, params)
    if sel is None:
        return Out(*fields)
    device = positions.values.device
    n, m, n_frames = sum(sel.sizes), sum(sel.out_sizes), len(sel.sizes)
    out_off = out_offsets(sel, device)
    offsets = positions.offsets.contiguous()
    outs, args, flags = [], [], []
    for f in fields:
        if f is None:
            outs.append(None)
            args += [offsets, offsets, 0]
            flags.append(False)
            continue
        src = f.values.contiguous()
        dst = torch.empty((m, *src.shape[1:]), dtype=src.dtype, device=device)
        outs.append(Ragged(dst, out_off, sel.out_sizes))
        s, d = _words(src, n), _words(dst, m)
        args += [s, d, s.shape[1]]
        flags.append(s.shape[1] > 0 and m > 0)
    key = None
    if intensities is not None:
        key = intensities.values.detach().contiguous()
        if key.dtype not in (torch.float32, torch.float64):
            key = key.float()  # float16, bfloat16, float8: exact in float32
    if m > 0:
        blocks = triton.cdiv(n, BLOCK)
        flag_kw = {f"H{k}": flags[k] for k in range(len(FIELDS))}
        with torch.cuda.device(device):
            for first in range(0, blocks, MAX_GRID):
                cap_kernel[(min(MAX_GRID, blocks - first),)](
                    offsets, out_off, key if key is not None else offsets,
                    *args,
                    n, n_frames, n_frames.bit_length(), sel.cap, first,
                    HAS_KEY=key is not None, **flag_kw,
                    BLOCK=BLOCK, BLOCK_J=BLOCK_J, num_warps=4,
                )
    return Out(*outs)
