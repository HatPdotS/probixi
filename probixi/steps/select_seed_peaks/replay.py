"""Replay adapters for the recorded calls of ``Indexer._seed_keep_indices``
(bench/capture/<mode>/<set>/select_seed_peaks).

Those records hold the kwargs ``q``, ``intensities`` and ``cap`` and the old
output: None where every peak is kept, else the index of the chosen peaks.
Each adapter runs one backend of the step and gives its output in that form,
as the facade does::

    bench/capture/replay.py DIR select_seed_peaks probixi.steps.select_seed_peaks.replay:select_seed_peaks_triton
"""

from __future__ import annotations

from . import STEP, Params


def _select(backend, q, intensities, cap):
    out = STEP.run(backend, q, intensities, Params(cap))
    return None if out.index.shape[0] == q.shape[0] else out.index


def select_seed_peaks_reference(q, intensities, cap):
    return _select("reference", q, intensities, cap)


def select_seed_peaks_triton(q, intensities, cap):
    return _select("triton", q, intensities, cap)


def select_seed_peaks_rust(q, intensities, cap):
    return _select("rust", q, intensities, cap)
