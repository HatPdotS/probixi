"""label_components: the reference against the former label_connected_components,
its ids in raster order, and the Triton (CUDA) union-find against the
reference, exactly (labels, count, foreground).

Masks: random at several densities, a checkerboard (diagonal links only), a
spiral and a long snake (long paths), blobs on every frame edge of a stack (no
frame joins its neighbour), one pixel wide and high frames, empty and full
masks, and a 2048 x 2048 frame with about two million foreground pixels.
"""

from __future__ import annotations

import pytest
import torch

from probixi import steps
from probixi.peakfinding.peaks.blobs import label_connected_components
from probixi.steps.label_components import Out

CUDA = torch.cuda.is_available()
STEP = steps.get("label_components")
#: Triton runs per mask
REPEATS = 10


def _random(shape, density, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=g) < density


def _checkerboard(H, W):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    return (yy + xx) % 2 == 0


def _spiral(n):
    m = torch.zeros((n, n), dtype=torch.bool)
    top, left, bottom, right = 0, 0, n - 1, n - 1
    while top <= bottom and left <= right:
        m[top, left:right + 1] = True
        m[top:bottom + 1, right] = True
        if top + 2 <= bottom:
            m[bottom, left:right + 1] = True
        if left + 2 <= right:
            m[top + 2:bottom + 1, left] = True
        top, left, bottom, right = top + 2, left + 2, bottom - 2, right - 2
        if left <= right:
            m[top - 1, left - 2] = True  # the link into the next turn
    return m


def _snake(H, W):
    m = torch.zeros((H, W), dtype=torch.bool)
    for r in range(0, H, 2):
        m[r] = True
        if r + 1 < H:
            m[r + 1, W - 1 if (r // 2) % 2 == 0 else 0] = True
    return m


def _edges(B, H, W):
    m = torch.zeros((B, H, W), dtype=torch.bool)
    m[:, 0, :] = True  # the top row of every frame touches the bottom row of the frame before
    m[:, -1, ::3] = True
    m[:, :, 0] = True
    return m


MASKS = {
    "empty": lambda: torch.zeros((7, 9), dtype=torch.bool),
    "full": lambda: torch.ones((13, 17), dtype=torch.bool),
    "sparse": lambda: _random((64, 80), 0.05),
    "medium": lambda: _random((64, 80), 0.3, 1),
    "dense": lambda: _random((64, 80), 0.6, 2),
    "checkerboard": lambda: _checkerboard(33, 47),
    "spiral": lambda: _spiral(61),
    "snake": lambda: _snake(40, 50),
    "stack": lambda: _random((5, 32, 40), 0.4, 3),
    "stack edges": lambda: _edges(4, 10, 12),
    "one row": lambda: _random((1, 200), 0.5, 4),
    "one column": lambda: _random((200, 1), 0.5, 5),
    "stack of single pixels": lambda: torch.ones((6, 1, 1), dtype=torch.bool),
    "big": lambda: _random((2048, 2048), 0.5, 6),
}


@pytest.mark.parametrize("name", [n for n in MASKS if n != "big"])
def test_reference_is_the_former_labelling(name):
    mask = MASKS[name]()
    out = STEP.run("reference", mask)
    labels, count, fg = label_connected_components(mask, return_foreground=True)
    assert isinstance(out, Out)
    assert torch.equal(out.labels, labels) and out.count == count and torch.equal(out.foreground, fg)


@pytest.mark.parametrize("name", [n for n in MASKS if n != "big"])
def test_ids_follow_the_first_pixels_in_raster_order(name):
    mask = MASKS[name]()
    out = STEP.run("reference", mask)
    flat = out.labels.reshape(-1)
    ids = flat[flat > 0]
    if ids.numel():
        # the first occurrence of each id, in raster order, is 1, 2, 3, ...
        first = torch.unique_consecutive(ids)
        seen, order = set(), []
        for v in first.tolist():
            if v not in seen:
                seen.add(v)
                order.append(v)
        assert order == list(range(1, out.count + 1))
    assert out.count == len(set(ids.tolist()))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", list(MASKS))
def test_triton_equals_reference(name):
    mask = MASKS[name]().cuda()
    ref = STEP.run("reference", mask)
    for rep in range(REPEATS):  # the threads' order varies: a race shows on some run
        out = STEP.run("triton", mask)
        assert out.count == ref.count, (name, rep)
        assert torch.equal(out.foreground, ref.foreground), (name, rep)
        assert torch.equal(out.labels, ref.labels), f"{name} run {rep}: {int((out.labels != ref.labels).sum())} px differ"


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_repeats_exactly():
    mask = MASKS["dense"]().cuda()
    first = STEP.run("triton", mask)
    for _ in range(5):
        again = STEP.run("triton", mask)
        assert torch.equal(again.labels, first.labels)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_dispatch_on_cuda_runs_the_kernels():
    steps.reset_counters()
    STEP(MASKS["stack"]().cuda())
    calls = steps.counters()["calls"]
    assert calls.get("label_components/triton", {}).get("calls") == 1, calls
