"""Replay adapters for the recorded calls of ``indexer.candidates.rank``
(bench/capture/<mode>/<set>/rank).

Those records hold the old signature, ``rank(soft, rmsd, n_indexed, valid,
min_indexed)``, and its ``Ranked`` (order, n_eligible): the step's ``Out``.
Each adapter runs one backend of the step on a record::

    bench/capture/replay.py DIR rank probixi.steps.rank.replay:rust
"""

from __future__ import annotations

from . import STEP, Params


def _run(backend, soft, rmsd, n_indexed, valid, min_indexed):
    return STEP.run(backend, soft, rmsd, n_indexed, valid, Params(int(min_indexed)))


def reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)
