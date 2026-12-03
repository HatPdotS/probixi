"""Replay adapters: mask_constants checked on the recorded calls of its consumers.

mask_constants runs once per mask, in calibration, so it has no records of its
own; its outputs are recorded as inputs of the functions that use them
(``bench/capture/main-reference-scoring/<set>/``):

- ``local_mean_var(residual, mask, 4, 9, count=, clip_hi=)``: ``count`` is
  ``annulus_count(mask, 4, 9)``;
- ``smooth_logits(logits, kernel, mask=, den=)``: ``den`` is
  ``mask_denominator(mask, kernel)``;
- ``matched_filter_z(z, kernel, mask, den=, zm=)``: ``den`` is
  ``matched_filter_denominator(mask, kernel)``.

Each adapter computes the constant with one backend of the step, prints one
JSON line comparing it with the recorded one (``Close``: rtol 1e-4, atol 1e-4
x its RMS), and returns the consumer's output computed with it, so that
``bench/capture/replay.py`` compares that with the recorded output::

    bin/wt replay wt-mask_constants smooth_logits \\
        probixi.steps.mask_constants.replay:smooth_logits_triton --mode main-reference-scoring
    bin/wt replay wt-mask_constants local_mean_var \\
        probixi.steps.mask_constants.replay:local_mean_var_rust --mode main-reference-scoring --arch cpu

The Rust adapters run the step on the CPU and hand the constant back to the
consumer's device. (Here rather than in tests/: on merlin's image another
package named ``tests`` shadows that folder.)
"""

from __future__ import annotations

import json
import sys

from ... import steps
from ...peakfinding.peaks import neighborhood
from .._capture import Close
from . import Params, dtype_name


def _constant(backend, mask, smooth_kernel, mf_kernels, params):
    step = steps.get("mask_constants")
    if backend == "rust":
        dev = mask.device
        out = step.run(
            "rust", mask.cpu(), None if smooth_kernel is None else smooth_kernel.cpu(),
            tuple(k.cpu() for k in mf_kernels), params,
        )
        return type(out)(*(None if v is None else v.to(dev) for v in out))
    return step.run(backend, mask, smooth_kernel, mf_kernels, params)


def _report(field, backend, recorded, mine):
    res = Close()(recorded.cpu(), mine.cpu())
    line = dict(constant=field, backend=backend, shape=list(mine.shape), **res)
    print(json.dumps(line), file=sys.stdout, flush=True)


def _local_mean_var(backend, residual, mask, inner_radius, outer_radius, count=None, clip_hi=None):
    dtype = count.dtype if count is not None else residual.dtype
    mine = _constant(backend, mask, None, (), Params((inner_radius, outer_radius), dtype_name(dtype))).count
    if count is not None:
        _report("count", backend, count, mine)
    return neighborhood.local_mean_var(residual, mask, inner_radius, outer_radius, count=mine, clip_hi=clip_hi)


def _smooth_logits(backend, logits, kernel, mask=None, den=None):
    mine = _constant(backend, mask, kernel, (), Params(None, dtype_name(kernel.dtype))).smooth_den
    if den is not None:
        _report("smooth_den", backend, den, mine)
    return neighborhood.smooth_logits(logits, kernel, mask=mask, den=mine)


def _matched_filter_z(backend, z, kernel, mask, den=None, zm=None):
    mine = _constant(backend, mask, None, (kernel,), Params(None, dtype_name(kernel.dtype))).mf_den[0]
    if den is not None:
        _report("mf_den", backend, den, mine)
    return neighborhood.matched_filter_z(z, kernel, mask, den=mine, zm=zm)


def _bind(fn, backend):
    def adapter(*args, **kwargs):
        return fn(backend, *args, **kwargs)

    adapter.__name__ = f"{fn.__name__.lstrip('_')}_{backend}"
    return adapter


local_mean_var_reference = _bind(_local_mean_var, "reference")
local_mean_var_triton = _bind(_local_mean_var, "triton")
local_mean_var_rust = _bind(_local_mean_var, "rust")
smooth_logits_reference = _bind(_smooth_logits, "reference")
smooth_logits_triton = _bind(_smooth_logits, "triton")
smooth_logits_rust = _bind(_smooth_logits, "rust")
matched_filter_z_reference = _bind(_matched_filter_z, "reference")
matched_filter_z_triton = _bind(_matched_filter_z, "triton")
matched_filter_z_rust = _bind(_matched_filter_z, "rust")
