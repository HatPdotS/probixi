"""Replay adapters for the recorded calls of ``indexer.candidates.first_pass``
(bench/capture/<mode>/<set>/first_pass).

Those records hold ``first_pass(passed)`` and its output as a plain tuple
(col, hit). Each adapter runs one backend of the step on a record and returns
that tuple::

    bench/capture/replay.py DIR first_pass probixi.steps.first_pass.replay:rust
"""

from __future__ import annotations

from . import STEP


def _run(backend, passed):
    return tuple(STEP.run(backend, passed))


def reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)
