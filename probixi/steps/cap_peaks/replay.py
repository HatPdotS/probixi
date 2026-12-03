"""Replay adapters for the recorded calls of ``Indexer._cap_peak_data``
(bench/capture/<mode>/<set>/cap_peaks).

A record holds one frame's arrays as kwargs (positions, intensities, sigmas,
weights, peak_bg, peak_npix, peak_nmask; each but positions may be None) and
the cap (``SeedConfig.max_index_peaks``), and the old method's 7-tuple as its
output. Each adapter runs that frame through one backend of the step and gives
the 7-tuple back::

    bench/capture/replay.py DIR cap_peaks probixi.steps.cap_peaks.replay:cap_peaks_triton

``with_cap`` makes adapters that impose a cap on the recorded frames, for
checking the kernels against the reference on real peaks (the recorded runs
use no cap).
"""

from __future__ import annotations

from . import STEP, cap_frames


def _run(backend, positions, intensities=None, sigmas=None, weights=None, peak_bg=None, peak_npix=None,
         peak_nmask=None, cap=None):
    frame = (positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask)
    return cap_frames([frame], cap, call=lambda *a: STEP.run(backend, *a))[0]


def cap_peaks_reference(*args, **kwargs):
    return _run("reference", *args, **kwargs)


def cap_peaks_triton(*args, **kwargs):
    return _run("triton", *args, **kwargs)


def cap_peaks_rust(*args, **kwargs):
    return _run("rust", *args, **kwargs)


def with_cap(backend: str, cap: int):
    """An adapter that runs ``backend`` with ``cap`` in place of the recorded one."""

    def adapter(*args, **kwargs):
        kwargs["cap"] = cap
        return _run(backend, *args, **kwargs)

    return adapter
