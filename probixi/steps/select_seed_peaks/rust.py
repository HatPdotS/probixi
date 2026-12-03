from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import ALL, BRIGHTEST, Out, Params, branch, keep_all, refusal

DEVICE = "cpu"

_FUNCTIONS = (
    "select_seed_peaks_bright_f32",
    "select_seed_peaks_bright_f64",
    "select_seed_peaks_near_f32",
    "select_seed_peaks_near_f64",
)


def available() -> Optional[str]:
    for name in _FUNCTIONS:
        why = has(name)
        if why:
            return why
    return None


def accepts(q: Tensor, intensities: Optional[Tensor], params: Params) -> Accept:
    why = refusal(q, intensities, params, "cpu")
    return Accept.none(why) if why else Accept.all()


def run(q: Tensor, intensities: Optional[Tensor], params: Params) -> Out:
    b = branch(q, intensities, params)
    if b == ALL:
        return keep_all(q)
    import probixi_native

    values = (intensities if b == BRIGHTEST else q).detach().contiguous()
    kind = "bright" if b == BRIGHTEST else "near"
    dtype = "f64" if values.dtype == torch.float64 else "f32"
    fn = getattr(probixi_native, f"select_seed_peaks_{kind}_{dtype}")
    index, capped = fn(values.numpy(), params.cap, threads())
    return Out(torch.from_numpy(index), torch.tensor(capped))
