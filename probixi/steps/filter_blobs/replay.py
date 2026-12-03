"""Replay adapters for the recorded calls of ``blobs.filter_blobs`` and
``blobs.footprint_cap`` (bench/capture/<mode>/<set>/{filter_blobs,footprint_cap}).

Those records hold the old signatures: ``filter_blobs(stats, size_min=...,
...)`` with a ``BlobStats`` and its keep mask, and ``footprint_cap(response_max,
scale, threshold, tolerance)`` with the footprint alone. Each adapter maps a
record to the step, runs one backend and gives the output in the recorded
form::

    bench/capture/replay.py DIR filter_blobs probixi.steps.filter_blobs.replay:filter_blobs_triton
    bench/capture/replay.py DIR footprint_cap probixi.steps.filter_blobs.replay:footprint_cap_rust

``footprint_cap`` runs as the step with ``size_max = 0``: its cap is then
``max(0, footprint)``, the footprint itself, which is never negative.
"""

from __future__ import annotations

from . import STEP, Params


def _filter(backend, stats, size_min=2, size_max=30, eccentricity_max=5.0, peakedness_min=1.2,
            footprint_scale=None, threshold=None, footprint_tolerance=4.0):
    params = Params(size_min, size_max, eccentricity_max, peakedness_min, footprint_scale, threshold,
                    footprint_tolerance)
    return STEP.run(backend, stats.size, stats.eccentricity, stats.peakedness, stats.response_max, params).keep


def _footprint(backend, response_max, scale, threshold, tolerance):
    import torch

    n = response_max.shape[0]
    size = torch.zeros(n, dtype=torch.int64, device=response_max.device)
    zero = torch.zeros_like(response_max)
    params = Params(size_min=1, size_max=0, footprint_scale=scale, threshold=threshold,
                    footprint_tolerance=tolerance)
    return STEP.run(backend, size, zero, zero, response_max, params).cap


def filter_blobs_reference(*args, **kwargs):
    return _filter("reference", *args, **kwargs)


def filter_blobs_triton(*args, **kwargs):
    return _filter("triton", *args, **kwargs)


def filter_blobs_rust(*args, **kwargs):
    return _filter("rust", *args, **kwargs)


def footprint_cap_reference(*args, **kwargs):
    return _footprint("reference", *args, **kwargs)


def footprint_cap_triton(*args, **kwargs):
    return _footprint("triton", *args, **kwargs)


def footprint_cap_rust(*args, **kwargs):
    return _footprint("rust", *args, **kwargs)
