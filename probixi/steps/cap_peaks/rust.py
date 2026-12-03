"""The Rust (CPU) kernel of cap_peaks (native/src/steps/cap_peaks.rs).

Each field goes over as its rows' bytes, (N, row bytes) uint8, so any dtype is
copied bit for bit; the intensities also go as float32 or float64 to rank.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from .._ragged import Ragged
from . import Out, Params, out_offsets, selection

DEVICE = "cpu"


def available() -> Optional[str]:
    return has("cap_peaks_f32") or has("cap_peaks_f64")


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
    for f in fields:
        if not isinstance(f, Ragged):
            continue
        if f.values.device.type != "cpu" or f.offsets.device.type != "cpu":
            return Accept.none("not on the CPU")
        if f.values.requires_grad:
            return Accept.none("the peak arrays need gradients")
    if intensities is not None and not intensities.values.is_floating_point():
        return Accept.none(f"intensities of {intensities.values.dtype}: the kernel ranks floating-point intensities")
    return Accept.all()


def _bytes(t: Tensor, n: int) -> Optional[Tensor]:
    # (n, ...) -> (n, row bytes) uint8, a view of a contiguous copy; None for empty rows
    w = 1
    for d in t.shape[1:]:
        w *= d
    if w * t.element_size() == 0:
        return None
    return t.detach().contiguous().reshape(n, w).view(torch.uint8)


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
    import probixi_native

    fields = (positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask)
    sel = selection(fields, params)
    if sel is None:
        return Out(*fields)
    n, m = sum(sel.sizes), sum(sel.out_sizes)
    out_off = out_offsets(sel, positions.values.device)
    rows = [None if f is None else _bytes(f.values, n) for f in fields]
    fn, key = probixi_native.cap_peaks_f32, None
    if intensities is not None:
        key = intensities.values.detach()
        if key.dtype == torch.float64:
            fn = probixi_native.cap_peaks_f64
        elif key.dtype != torch.float32:
            key = key.float()  # float16, bfloat16, float8: exact in float32
        key = key.contiguous().numpy()
    got = fn(
        positions.offsets.contiguous().numpy(),
        key,
        sel.cap,
        *(None if r is None else r.numpy() for r in rows),
        threads(),
    )
    outs = []
    for f, r, g in zip(fields, rows, got):
        if f is None:
            outs.append(None)
            continue
        shape, dtype = (m, *f.values.shape[1:]), f.values.dtype
        values = torch.empty(shape, dtype=dtype) if r is None else torch.from_numpy(g).view(dtype).reshape(shape)
        outs.append(Ragged(values, out_off, sel.out_sizes))
    return Out(*outs)
