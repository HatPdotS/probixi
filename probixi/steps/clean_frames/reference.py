from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from . import Out, Params, check, compare_dtype


def clean_frames(
    frames: Tensor,
    below: Tensor,
    above: Tensor,
    equal: Tensor,
    fill: Optional[Tensor],
    params: Params = Params(),
) -> Out:
    check(frames, below, above, equal, fill)
    dtype = getattr(torch, params.dtype)
    cd = compare_dtype(frames)
    v = frames.to(cd)
    ok = torch.isfinite(v) & (v >= below.to(cd)) & (v <= above.to(cd))
    for e in equal.to(cd):
        ok &= v != e  # NaN (no flag) is never equal
    x = frames.to(dtype)
    if fill is not None:
        x = torch.where(ok, x, fill.to(dtype))
    return Out(x, ok)
