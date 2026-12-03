from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .._dispatch import Accept
from .._native import has, threads
from . import Out, Params

DEVICE = "cpu"

_INTS = (torch.int32, torch.int64)
_FLOATS = (torch.float32, torch.float64)


def available() -> Optional[str]:
    return has("pair_cc_f32") or has("pair_cc_f64")


def accepts(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Accept:
    if any(t.dtype not in _INTS for t in (offsets, keys_a, groups_a, keys_b, partners)):
        return Accept.none("offsets, keys, groups and partners must be int32 or int64")
    if vals_a.dtype not in _FLOATS or vals_b.dtype != vals_a.dtype:
        return Accept.none(f"{vals_a.dtype}, {vals_b.dtype}: the kernel takes float32 or float64 values of one dtype")
    if vals_a.requires_grad or vals_b.requires_grad:
        return Accept.none("the values need gradients")
    return Accept.all()


def _int64(t: Tensor):
    return t.to(torch.int64).contiguous().numpy()


def run(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Out:
    import probixi_native

    fn = probixi_native.pair_cc_f32 if vals_a.dtype == torch.float32 else probixi_native.pair_cc_f64
    cc, novl = fn(
        _int64(offsets),
        _int64(keys_a),
        vals_a.contiguous().numpy(),
        _int64(groups_a),
        _int64(keys_b),
        vals_b.contiguous().numpy(),
        _int64(partners),
        max(0, int(params.n_groups)),
        threads(),
    )
    return Out(torch.from_numpy(cc), torch.from_numpy(novl))
