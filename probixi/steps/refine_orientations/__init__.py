"""refine_orientations: refine candidate orientations of each frame with B known.

``refine_orientations(A, q, weights, params) -> Out``

Adam on each candidate's axis-angle rotation, ``A = R(omega) A0``, minimising
the weighted mean square q residual of its inliers (peaks within
``q_tolerance`` of ``A hkl``, ``hkl = round(A^-1 q)``). The hkl and inliers are
assigned from A0, then again every ``reassign_every`` steps (never if it is not
positive), and once more from the result.

- ``A``: ``Ragged`` over frames, the frame's candidates (K_f, 3, 3).
- ``q``: ``Ragged`` over frames, the frame's peaks (N_f, 3), in the dtype of A.
- ``weights``: ``Ragged`` over frames (N_f,) detection weights, or None (all 1).
- ``Out``, ``Ragged`` over frames unless noted:
  ``A`` (K_f, 3, 3), ``rmsd`` and ``soft_score`` (K_f,) in A's dtype,
  ``n_indexed`` (K_f,) int64; ``indexed`` (K_f N_f,) bool and ``hkl``
  (K_f N_f, 3) int64, candidate-major (each candidate's run of the frame's
  peaks); ``history`` (F, max_iters), per frame the loss summed over its
  candidates at each step, on the device.

Items are frames. Every size is taken by every backend: the Triton kernel loops
over chunks of peaks (docs/design/step-backends.md §13, A′1). No host sync,
given host sizes of ``A`` and ``q`` (a ``Ragged`` built from known sizes).
A singular candidate gives undefined hkl and no inliers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence

from .._capture import Close, Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor

    from ...indexer.refine import RefineResult
    from .._ragged import Ragged


class Params(NamedTuple):
    q_tolerance: float = 0.02
    lr: float = 1e-3
    max_iters: int = 200
    reassign_every: int = 10
    min_indexed: int = 6


class Out(NamedTuple):
    A: "Ragged"
    rmsd: "Ragged"
    n_indexed: "Ragged"
    soft_score: "Ragged"
    indexed: "Ragged"
    hkl: "Ragged"
    history: "Tensor"


def pairs(A: "Ragged", q: "Ragged") -> tuple[list[int], "Tensor"]:
    """Host sizes and device offsets of the (candidate, peak) runs per frame:
    frame f holds K_f N_f pairs. Needs host sizes (one sync otherwise)."""
    from .._ragged import Ragged

    sizes = [k * n for k, n in zip(A.host().sizes, q.host().sizes)]
    return sizes, Ragged._offsets(sizes, A.values.device)


def pack(
    A: Sequence["Tensor"], q: Sequence["Tensor"], weights: Optional[Sequence[Optional["Tensor"]]] = None
) -> tuple["Ragged", "Ragged", Optional["Ragged"]]:
    """The step's arguments from per-frame lists; a frame's weights of None are 1."""
    import torch

    from .._ragged import Ragged

    if len(A) != len(q) or (weights is not None and len(weights) != len(q)):
        raise ValueError("candidates, peaks and weights must have one entry per frame")
    like = A[0] if len(A) else torch.zeros(0, 3, 3)
    RA = Ragged.from_list(list(A), like=like.new_zeros(0, 3, 3))
    Rq = Ragged.from_list(list(q), like=like.new_zeros(0, 3))
    if weights is None:
        return RA, Rq, None
    w = [
        (x if x is not None else torch.ones(len(p), dtype=p.dtype, device=p.device)).to(
            device=Rq.device, dtype=Rq.values.dtype
        )
        for x, p in zip(weights, q)
    ]
    return RA, Rq, Ragged.from_list(w, like=like.new_zeros(0))


def unpack(out: Out, n_peaks: Sequence[int]) -> list["RefineResult"]:
    """One ``RefineResult`` per frame (views), given each frame's peak count."""
    from ...indexer.refine import RefineResult

    runs = [getattr(out, f).runs() for f in ("A", "rmsd", "n_indexed", "soft_score", "indexed", "hkl")]
    results = []
    for f, (A, rmsd, n_indexed, soft, indexed, hkl) in enumerate(zip(*runs)):
        k, n = A.shape[0], int(n_peaks[f])
        results.append(
            RefineResult(
                A=A,
                rmsd=rmsd,
                n_indexed=n_indexed,
                soft_score=soft,
                indexed=indexed.view(k, n),
                hkl=hkl.view(k, n, 3),
                history=out.history[f],
            )
        )
    return results


STEP = Step(
    "refine_orientations",
    reference="probixi.steps.refine_orientations.reference:refine_orientations",
    backends={
        "triton": "probixi.steps.refine_orientations.triton",
        "rust": "probixi.steps.refine_orientations.rust",
    },
    items="frames",
    item_args=("A", "q", "weights"),
    compare=dict(
        A=Close(),
        rmsd=Close(),
        soft_score=Close(),
        n_indexed=Exact(),
        indexed=Exact(),
        hkl=Exact(),
        history=Close(),
    ),
)
