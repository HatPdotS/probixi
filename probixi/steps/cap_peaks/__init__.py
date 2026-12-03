"""cap_peaks: keep each frame's brightest peaks.

``cap_peaks(positions, intensities, sigmas, weights, peak_bg, peak_npix,
peak_nmask, params) -> Out``, the same seven fields.

The pure form of ``Indexer._cap_peak_data`` (``SeedConfig.max_index_peaks``),
over every frame of a batch at once.

- ``positions``: ``Ragged`` over frames, (N_f, 2) (row, col); its run sizes
  must be on the host (``Ragged.from_list`` / ``from_sizes``) when a frame may
  exceed the cap, since they set the output's sizes.
- ``intensities``, ``sigmas``, ``weights``, ``peak_bg``, ``peak_npix``,
  ``peak_nmask``: ``Ragged`` with the runs of ``positions`` ((N_f, ...), any
  dtype), or None.
- ``params.cap``: peaks kept per frame; None keeps every peak.

A frame with at most ``cap`` peaks (and every frame when ``cap`` is None) keeps
its peaks in their order. A frame with more keeps the ``cap`` of largest
intensity, brightest first: NaN above +inf, -0.0 equal to 0.0, and equal
intensities in the order of their peaks (``torch.topk`` leaves that order
open; this is the order it gives on the CPU). Without intensities it keeps its
first ``cap`` peaks. Every field follows the same selection, so each kept peak
keeps its own photometry. When no frame exceeds the cap, the output is the
input, the same ``Ragged`` objects.

Items are frames. The output sizes are ``min(N_f, cap)``, known on the host;
no host sync. Outputs are copies of input rows, so every backend must give
them bit for bit (rule :class:`Same`). The reference takes any dtype; the
kernels copy rows of any dtype and rank floating-point intensities (float16
and bfloat16 through float32, exactly).
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence

from .._dispatch import Step
from .._ragged import Ragged

if TYPE_CHECKING:
    from torch import Tensor

#: the fields, in argument and output order
FIELDS = ("positions", "intensities", "sigmas", "weights", "peak_bg", "peak_npix", "peak_nmask")


class Params(NamedTuple):
    #: peaks kept per frame, the brightest; None keeps every peak
    cap: Optional[int] = None


class Out(NamedTuple):
    positions: Ragged
    intensities: Optional[Ragged]
    sigmas: Optional[Ragged]
    weights: Optional[Ragged]
    peak_bg: Optional[Ragged]
    peak_npix: Optional[Ragged]
    peak_nmask: Optional[Ragged]


class Same:
    """Values agree bit for bit as numbers: equal, with the same sign of zero,
    NaN where the reference has NaN. The step only selects and copies rows."""

    def __call__(self, ref: "Tensor", out: "Tensor") -> dict:
        import torch

        if ref.shape != out.shape or ref.dtype != out.dtype:
            return dict(rule="same", n=ref.numel(), failed=ref.numel(),
                        note=f"{tuple(out.shape)} {out.dtype} != {tuple(ref.shape)} {ref.dtype}")
        if ref.is_floating_point() or ref.is_complex():
            r, o = torch.view_as_real(ref) if ref.is_complex() else ref, torch.view_as_real(out) if out.is_complex() else out
            nan_r, nan_o = torch.isnan(r), torch.isnan(o)
            good = (nan_r & nan_o) | ((r == o) & (torch.signbit(r) == torch.signbit(o)) & ~nan_o)
            bad = ~good
            if ref.is_complex():
                bad = bad.any(dim=-1)
        else:
            bad = ref != out
        return dict(rule="same", n=int(ref.numel()), failed=int(bad.sum()))


def check(params: Params) -> Optional[int]:
    """The cap as an int (None for none); ValueError for one the step does not take."""
    cap = params.cap
    if cap is None:
        return None
    if isinstance(cap, bool):
        raise ValueError("cap must be an integer >= 0 or None, not a bool")
    try:
        cap = operator.index(cap)
    except TypeError:
        raise ValueError(f"cap must be an integer >= 0 or None, not {cap!r}") from None
    if cap < 0:
        raise ValueError(f"cap must be >= 0, not {cap}")
    return cap


class Selection(NamedTuple):
    """What a backend has to do in one call: the cap, the frames' peak counts
    and the counts kept (both on the host)."""

    cap: int
    sizes: tuple
    out_sizes: tuple


def selection(fields: Sequence[Optional[Ragged]], params: Params) -> Optional[Selection]:
    """Check one call's arguments; None when every frame stays as it is.

    Host metadata only: the cap, the shapes and the host sizes of the runs.
    """
    cap = check(params)
    positions = fields[0]
    if not isinstance(positions, Ragged):
        raise TypeError(f"positions must be a Ragged over frames, not {type(positions).__name__}")
    n_frames, total = len(positions), positions.values.shape[0]
    for name, f in zip(FIELDS[1:], fields[1:]):
        if f is None:
            continue
        if not isinstance(f, Ragged):
            raise TypeError(f"{name} must be a Ragged with the runs of positions, or None")
        if (
            len(f) != n_frames
            or f.values.shape[0] != total
            or (f.sizes is not None and positions.sizes is not None and f.sizes != positions.sizes)
        ):
            raise ValueError(f"{name} must have the runs of positions")
    if cap is None or total <= cap:
        return None
    if positions.sizes is None:
        raise ValueError(
            "cap_peaks needs the frames' peak counts on the host: build positions with "
            "Ragged.from_list or Ragged.from_sizes"
        )
    sizes = positions.sizes
    if all(n <= cap for n in sizes):
        return None
    return Selection(cap, sizes, tuple(min(n, cap) for n in sizes))


def offsets_of(sizes: Sequence[int], device) -> "Tensor":
    """Offsets (int64 on ``device``) of runs of host-known ``sizes``.

    As ``Ragged._offsets``, but asynchronous on CUDA only: there a copy from
    pageable memory is staged before it returns; on MPS it is not, and the
    temporary would be read after it is freed.
    """
    import itertools

    import torch

    device = torch.device(device)
    host = torch.tensor([0, *itertools.accumulate(sizes)], dtype=torch.int64)
    return host.to(device, non_blocking=device.type == "cuda")


def out_offsets(sel: Selection, device) -> "Tensor":
    """The output's offsets (int64 on ``device``), from the host sizes."""
    return offsets_of(sel.out_sizes, device)


def cap_frames(frames: Sequence[Sequence[Optional["Tensor"]]], cap: Optional[int], call=None) -> list:
    """Cap each frame's peaks: the driver's packing around the step.

    Parameters
    ----------
    frames : sequence of 7-tuples
        Per frame ``(positions, intensities, sigmas, weights, peak_bg,
        peak_npix, peak_nmask)``, positions a tensor, the rest tensors or None.
    cap : int or None
        ``SeedConfig.max_index_peaks``.
    call : callable, optional
        Runs the step on the packed arguments; default the dispatched step.

    Returns
    -------
    list of 7-tuples
        The capped fields per frame, views of the step's output.

    Frames whose fields share presence, dtype, device and trailing shape go
    through the step in one call (normally all of them); no host sync.
    """
    import torch

    call = call or STEP
    params = Params(cap)
    frames = [tuple(f) for f in frames]
    for f in frames:
        if len(f) != len(FIELDS):
            raise ValueError(f"a frame has {len(FIELDS)} fields, positions first")
    groups: dict = {}
    for k, f in enumerate(frames):
        layout = tuple(None if t is None else (t.dtype, t.device, tuple(t.shape[1:])) for t in f)
        groups.setdefault(layout, []).append(k)
    result: list = [None] * len(frames)
    for layout, ks in groups.items():
        sizes = [len(frames[k][0]) for k in ks]
        offsets = offsets_of(sizes, frames[ks[0]][0].device)
        packed = []
        for j, present in enumerate(layout):
            if present is None:
                packed.append(None)
                continue
            runs = [frames[k][j] for k in ks]
            values = runs[0] if len(runs) == 1 else torch.cat(runs)
            packed.append(Ragged(values, offsets, sizes))
        out = call(*packed, params)
        columns = [[None] * len(ks) if r is None else r.runs() for r in out]
        for n, k in enumerate(ks):
            result[k] = tuple(col[n] for col in columns)
    return result


STEP = Step(
    "cap_peaks",
    reference="probixi.steps.cap_peaks.reference:cap_peaks",
    backends={"triton": "probixi.steps.cap_peaks.triton", "rust": "probixi.steps.cap_peaks.rust"},
    items="frames",
    item_args=FIELDS,
    compare={name: Same() for name in FIELDS},
)
