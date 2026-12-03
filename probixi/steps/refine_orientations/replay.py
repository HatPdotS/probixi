"""Replay adapters for the recorded refine_orientations calls of phase A.

Those records (bench/capture/main/<set>/refine_orientations) hold the step's
old signature: per-frame lists of candidates, peaks and weights, and a list of
RefineResult whose history is the loss summed over every candidate of the call.
Each adapter maps a record to the step (``Ragged`` over frames), runs one
backend and gives the output in the recorded form::

    bench/capture/replay.py DIR refine_orientations probixi.steps.refine_orientations.replay:triton
"""

from __future__ import annotations

from . import STEP, pack, unpack


def _run(backend, A, q, weights, params):
    out = STEP.run(backend, *pack(A, q, weights), params)
    results = unpack(out, [len(x) for x in q])
    batch = out.history.sum(0)
    for r in results:
        r.history = batch
    return results


def reference(A, q, weights, params):
    return _run("reference", A, q, weights, params)


def triton(A, q, weights, params):
    return _run("triton", A, q, weights, params)


def rust(A, q, weights, params):
    return _run("rust", A, q, weights, params)
