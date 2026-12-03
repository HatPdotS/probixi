"""Replay adapters: the recorded matched-filter calls through the step matched_filter.

    bin/wt replay wt-matched_filter matched_filter_z tests.replay_matched_filter:z_triton \
        --mode main-reference-scoring
    bin/wt replay wt-matched_filter matched_filter_z_stack tests.replay_matched_filter:stack_rust \
        --mode batched --arch cpu

``matched_filter_z(z, kernel, mask, den=, zm=)`` (main, z (H, W); ``zm`` is
``z * mask``) and the batched pipeline's ``matched_filter_z_stack(z, kernel,
mask, den=)`` (z (B, H, W); the call site divides by ``mf_scale`` afterwards,
so the record has scale 1) both map to ``matched_filter(z, kernel, mask, den,
Params())`` and return its ``T``.
"""

from __future__ import annotations

from probixi import steps
from probixi.peakfinding.peaks.neighborhood import matched_filter_denominator
from probixi.steps.matched_filter import Params


def _run(backend, z, kernel, mask, den=None, zm=None):
    if den is None:
        den = matched_filter_denominator(mask, kernel).to(z)
    return steps.get("matched_filter").run(backend, z, kernel, mask, den, Params()).T


def z_reference(z, kernel, mask, den=None, zm=None):
    return _run("reference", z, kernel, mask, den, zm)


def z_triton(z, kernel, mask, den=None, zm=None):
    return _run("triton", z, kernel, mask, den, zm)


def z_rust(z, kernel, mask, den=None, zm=None):
    return _run("rust", z, kernel, mask, den, zm)


stack_reference, stack_triton, stack_rust = z_reference, z_triton, z_rust
