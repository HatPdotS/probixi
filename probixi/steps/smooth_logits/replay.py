"""Replay adapters: the recorded smooth_logits calls through the step's backends.

    bin/wt replay wt-smooth_logits smooth_logits probixi.steps.smooth_logits.replay:triton \\
        --mode main-reference-scoring
    bin/wt replay wt-smooth_logits smooth_logits probixi.steps.smooth_logits.replay:rust \\
        --mode main-reference-scoring --arch cpu

The records are ``neighborhood.smooth_logits(logits, kernel, mask=, den=)``
calls, the step's own signature; the step returns ``Out(smoothed)`` where the
record holds the bare tensor, so these return ``smoothed``. A missing ``den``
is computed as the facade does. (Here rather than in tests/: on merlin's image
another package named ``tests`` shadows that folder.)
"""

from __future__ import annotations

from ... import steps
from ...peakfinding.peaks.neighborhood import mask_denominator


def _run(backend, logits, kernel, mask=None, den=None):
    if mask is not None and den is None:
        den = mask_denominator(mask, kernel)
    return steps.get("smooth_logits").run(backend, logits, kernel, mask, den).smoothed


def reference(logits, kernel, mask=None, den=None):
    return _run("reference", logits, kernel, mask, den)


def triton(logits, kernel, mask=None, den=None):
    return _run("triton", logits, kernel, mask, den)


def rust(logits, kernel, mask=None, den=None):
    return _run("rust", logits, kernel, mask, den)
