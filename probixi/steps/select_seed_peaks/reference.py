from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from . import ALL, BRIGHTEST, Out, Params, branch, keep_all

INT64_MAX = 2**63 - 1


def ordered(x: Tensor) -> Tensor:
    """int64 keys in the order of ``x``: -0.0 equal to +0.0, NaN above +inf.

    A float's bits read as a signed integer order the non-negative floats;
    flipping all but the sign bit of the negative ones orders those too.
    float16 and bfloat16 widen to float32 first (exactly); integers and bools
    are their own keys.
    """
    if not x.is_floating_point():
        return x.to(torch.int64)
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    x = torch.where(x == 0, torch.zeros_like(x), x)
    if x.dtype == torch.float64:
        bits = x.view(torch.int64)
        key = torch.where(bits < 0, bits ^ 0x7FFFFFFFFFFFFFFF, bits)
    else:
        bits = x.view(torch.int32)
        key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    return torch.where(torch.isnan(x), INT64_MAX, key)


def nearness(q: Tensor) -> Tensor:
    """Keys ordering peaks by ascending ``(x*x + y*y) + z*z``, NaN last.

    Computed in the dtype of ``q`` (float32 or float64; others in float32),
    one rounded operation at a time, as the kernels do.
    """
    if q.dtype not in (torch.float32, torch.float64):
        q = q.float()
    x, y, z = q.unbind(-1)
    s = x * x + y * y + z * z
    return -1 - ordered(s)


def select_seed_peaks(q: Tensor, intensities: Optional[Tensor], params: Params) -> Out:
    b = branch(q, intensities, params)
    if b == ALL:
        return keep_all(q)
    key = ordered(intensities) if b == BRIGHTEST else nearness(q)
    # descending; stable, so equal keys keep the lower index first
    index = torch.sort(key, descending=True, stable=True).indices[: params.cap]
    return Out(index, torch.ones((), dtype=torch.bool, device=index.device))
