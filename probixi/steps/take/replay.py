"""Replay adapters for the recorded calls of ``indexer.candidates.take``
(bench/capture/<mode>/<set>/take).

Those records hold the old signature, ``take(ranked, start, count)`` with a
``Ranked`` (order, n_eligible), and its output as a plain tuple (index, real).
Each adapter runs one backend of the step on a record and returns that tuple::

    bench/capture/replay.py DIR take probixi.steps.take.replay:triton
"""

from __future__ import annotations

from . import STEP, Params


def _run(backend, ranked, start, count):
    return tuple(STEP.run(backend, ranked.order, ranked.n_eligible, Params(int(start), int(count))))


def reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)
