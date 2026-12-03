"""The recorded call's form, for ``bench/capture/replay.py``.

Calls of ``neighborhood.local_mean_var`` were recorded before the step existed
(bench/capture/<mode>/<set>/local_mean_var): args ``(residual, mask,
inner_radius, outer_radius)``, kwargs ``count`` and ``clip_hi``, output the
tuple ``(mean, var)``. Each function here runs one backend of the step on such
a call and returns that tuple::

    replay.py DIR local_mean_var probixi.steps.local_mean_var.replay:triton

(The workspace's environments carry a ``tests`` package of their own, so an
adapter under ``tests/`` would not import.)
"""

from __future__ import annotations

from . import STEP, Params


def _run(backend, residual, mask, inner_radius, outer_radius, count=None, clip_hi=None):
    out = STEP.run(backend, residual, mask, count, clip_hi, Params(inner_radius, outer_radius))
    return out.mean, out.var


def reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)
