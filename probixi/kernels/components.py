"""Triton kernels of the step label_components: 8-connected components of a
mask (a frame or a stack of frames) by union-find, any size.

``PARENT`` is indexed by pixel (flat, int32); only foreground pixels are read
or written. Every pixel's parent is a pixel of its component with an index no
larger than its own: unions link the larger root under the smaller with an
atomic minimum, and path halving stores a grandparent. So there are no
cycles, and when every union is done each component's root is its smallest
pixel, the first in raster order, whatever order the threads ran in.

1. ``init``: ``parent[p] = p`` for every foreground pixel.
2. ``union``: each foreground pixel joins its foreground neighbours above and
   to the left (the other four come from the neighbours' side); neighbours
   never cross a frame of the stack.
3. ``roots``: every pixel's parent set to its root, found by reading only (a
   halving store there could put an intermediate ancestor back over a root
   another thread has just stored); ``flag`` marks the roots.
4. ``mark``: a root's parent becomes ``-id``, its blob id (the rank of its
   flag, 1-based, from a cumsum), so ids follow the blobs' first pixels.
5. ``label``: every foreground pixel's id into the int64 labels.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _find(PARENT, x, active):
    # x's root, halving the path on the way (parent[x] = its grandparent)
    p = tl.load(PARENT + x, mask=active, other=0)
    going = active & (p != x)
    while tl.max(going.to(tl.int32), 0) > 0:
        g = tl.load(PARENT + p, mask=going, other=0)
        tl.store(PARENT + x, g, mask=going)
        x = tl.where(going, g, x)
        p = tl.load(PARENT + x, mask=going, other=0)
        going = going & (p != x)
    return x


@triton.jit
def _root(PARENT, x, active):
    # x's root, reading only: the final pass must not store an intermediate
    # ancestor over a pixel whose root another thread has just stored
    p = tl.load(PARENT + x, mask=active, other=0)
    going = active & (p != x)
    while tl.max(going.to(tl.int32), 0) > 0:
        x = tl.where(going, p, x)
        p = tl.load(PARENT + x, mask=going, other=0)
        going = going & (p != x)
    return x


@triton.jit
def _union(PARENT, a, b, todo):
    # one component for a and b: the larger root goes under the smaller; when
    # another thread moved that root first, retry from its new parent
    while tl.max(todo.to(tl.int32), 0) > 0:
        a = _find(PARENT, a, todo)
        b = _find(PARENT, b, todo)
        lo = tl.minimum(a, b)
        hi = tl.maximum(a, b)
        todo = todo & (a != b)
        old = tl.atomic_min(PARENT + hi, lo, mask=todo)
        todo = todo & (old != hi)
        a = tl.where(todo, old, a)
        b = tl.where(todo, lo, b)


@triton.jit
def init(FG, PARENT, K, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = k < K
    p = tl.load(FG + k, mask=live, other=0)
    tl.store(PARENT + p, p, mask=live)


@triton.jit
def _neighbour(MASK, p, r, c, live, dr: tl.constexpr, dc: tl.constexpr, W):
    # the (dr, dc) neighbour of p (dr <= 0: up or level), and whether it is foreground
    ok = live & (r + dr >= 0) & (c + dc >= 0) & (c + dc < W)
    q = p + (dr * W + dc)
    ok = ok & (tl.load(MASK + q, mask=ok, other=0) != 0)
    return q, ok


@triton.jit
def union(FG, PARENT, MASK, K, H, W, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = k < K
    p = tl.load(FG + k, mask=live, other=0)
    rem = p % (H * W)
    r = rem // W
    c = rem - r * W
    q, ok = _neighbour(MASK, p, r, c, live, -1, -1, W)
    _union(PARENT, p, q, ok)
    q, ok = _neighbour(MASK, p, r, c, live, -1, 0, W)
    _union(PARENT, p, q, ok)
    q, ok = _neighbour(MASK, p, r, c, live, -1, 1, W)
    _union(PARENT, p, q, ok)
    q, ok = _neighbour(MASK, p, r, c, live, 0, -1, W)
    _union(PARENT, p, q, ok)


@triton.jit
def roots(FG, PARENT, FLAG, K, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = k < K
    p = tl.load(FG + k, mask=live, other=0)
    root = _root(PARENT, p, live)
    tl.store(PARENT + p, root, mask=live)
    tl.store(FLAG + k, (root == p).to(tl.int32), mask=live)


@triton.jit
def mark(FG, PARENT, FLAG, RANK, K, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = k < K
    is_root = live & (tl.load(FLAG + k, mask=live, other=0) != 0)
    p = tl.load(FG + k, mask=is_root, other=0)
    tl.store(PARENT + p, -tl.load(RANK + k, mask=is_root, other=0), mask=is_root)


@triton.jit
def label(FG, PARENT, OUT, K, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = k < K
    p = tl.load(FG + k, mask=live, other=0)
    v = tl.load(PARENT + p, mask=live, other=-1)
    ident = tl.where(v < 0, -v, -tl.load(PARENT + v, mask=live & (v >= 0), other=0))
    tl.store(OUT + p, ident.to(tl.int64), mask=live)
