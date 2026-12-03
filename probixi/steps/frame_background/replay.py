"""The recorded call's form, for ``bench/capture/replay.py``.

Calls of ``FrameRadialNoise._frame_models`` were recorded before the step
existed (bench/capture/batched/<set>/frame_background): kwargs ``x`` and the
file model's ``s, read, gain, bins, n_bins, cap, good, ring_info, weight,
reference_profile, valid_mask`` and ``constants`` (a dict of the module's
constants), output the tuple ``(mean, var, prof, level, sigma)``. Each function
here runs one backend of the step on such a call and returns that tuple::

    replay.py DIR frame_background probixi.steps.frame_background.replay:triton

(The workspace's environments carry a ``tests`` package of their own, so an
adapter under ``tests/`` would not import.)
"""

from __future__ import annotations

from . import STEP, params_of


def _run(backend, *args, **kwargs):
    if "constants" in kwargs:
        kwargs = dict(kwargs, constants=params_of(kwargs["constants"]))
    return tuple(STEP.run(backend, *args, **kwargs))


def reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)
