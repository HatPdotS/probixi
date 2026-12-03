from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._ragged import Ragged
from . import Out, Params, Selection, out_offsets, selection


def sort_key(intensities: Tensor) -> Tensor:
    """Intensities as a key that sorts alike on every device: -0.0 as 0.0, and
    every NaN as the positive quiet NaN (largest under torch.sort)."""
    x = intensities.detach()
    if x.dtype == torch.bool:
        return x.to(torch.uint8)
    if not x.is_floating_point():
        return x
    x = x + 0.0  # -0.0 + 0.0 is +0.0
    return torch.where(torch.isnan(x), x.new_full((), float("nan")), x)


def source_rows(offsets: Tensor, sel: Selection, out_off: Tensor, intensities: Optional[Tensor]) -> Tensor:
    """For each output row, the input row it copies (int64, on the device).

    Rows are ranked within their frame by two stable sorts: by intensity
    (descending), then by frame. Frames within the cap keep their order.
    """
    device = offsets.device
    n, m = sum(sel.sizes), sum(sel.out_sizes)
    frames = torch.arange(len(sel.sizes), device=device)
    order = None
    if intensities is not None:
        counts = offsets.diff()
        frame = torch.repeat_interleave(frames, counts, output_size=n)
        perm = torch.sort(sort_key(intensities), descending=True, stable=True).indices
        perm = perm[torch.sort(frame[perm], stable=True).indices]
        capped = (counts > sel.cap)[frame]
        order = torch.where(capped, perm, torch.arange(n, device=device))
    slot_frame = torch.repeat_interleave(frames, out_off.diff(), output_size=m)
    rows = offsets[slot_frame] + (torch.arange(m, device=device) - out_off[slot_frame])
    return rows if order is None else order[rows]


def cap_peaks(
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
    out_off = out_offsets(sel, positions.values.device)
    src = source_rows(positions.offsets, sel, out_off, None if intensities is None else intensities.values)
    return Out(
        *(None if f is None else Ragged(f.values.index_select(0, src), out_off, sel.out_sizes) for f in fields)
    )
