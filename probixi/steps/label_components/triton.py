"""label_components on CUDA: union-find (probixi/kernels/components.py), exact
for any number of foreground pixels. Reads the foreground count and the blob
count back to the host, as the reference does."""

from __future__ import annotations

import torch
from torch import Tensor

from .._dispatch import Accept
from . import Out, check

DEVICE = "cuda"
BLOCK = 512
#: pixel indices are int32 in the kernels
MAX_PIXELS = 2**31 - 1


def accepts(mask) -> Accept:
    if mask.numel() > MAX_PIXELS:
        return Accept.none(f"{mask.numel()} pixels: the kernels index pixels in int32")
    return Accept.all()


def run(mask: Tensor) -> Out:
    check(mask)
    from triton import cdiv

    from ...kernels import components as k

    H, W = mask.shape[-2:]
    flat = mask.reshape(-1)
    if flat.dtype != torch.bool:
        flat = flat.to(torch.bool)
    foreground = flat.nonzero(as_tuple=True)[0]
    K = int(foreground.numel())
    labels = torch.zeros(mask.shape, dtype=torch.long, device=mask.device)
    if K == 0:
        return Out(labels, 0, foreground)
    with torch.cuda.device(mask.device):
        fg = foreground.to(torch.int32)
        m8 = flat.contiguous().view(torch.uint8)
        parent = torch.empty(flat.numel(), dtype=torch.int32, device=mask.device)
        flag = torch.empty(K, dtype=torch.int32, device=mask.device)
        grid = (cdiv(K, BLOCK),)
        opts = dict(BLOCK=BLOCK, num_warps=4)
        k.init[grid](fg, parent, K, **opts)
        k.union[grid](fg, parent, m8, K, H, W, **opts)
        k.roots[grid](fg, parent, flag, K, **opts)
        rank = torch.cumsum(flag, 0, dtype=torch.int32)
        count = int(rank[-1])
        k.mark[grid](fg, parent, flag, rank, K, **opts)
        k.label[grid](fg, parent, labels, K, **opts)
    return Out(labels, count, foreground)
