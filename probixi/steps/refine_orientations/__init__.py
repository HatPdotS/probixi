"""refine_orientations: refine candidate orientations of each frame with B known.

``refine_orientations(A, q, weights, params) -> list[RefineResult]``

- ``A``: per frame, the candidates' (K_f, 3, 3) orientation matrices.
- ``q``: per frame, the observed peaks' (N_f, 3) q.
- ``weights``: per frame (N_f,) detection weights, or None.
- one ``RefineResult`` per frame: A, rmsd, n_indexed, soft_score (K_f,),
  indexed (K_f, N_f), hkl (K_f, N_f, 3).

Items are frames. The Triton kernel takes a batch only if every frame has 1 to
128 candidates and 1 to 8192 peaks (on this branch the kernel scales its warps
with the peaks); otherwise the whole batch falls back to the reference, and is
counted and warned about. The cap is a defect of the kernel, not a rule: it
goes when the kernel loops over chunks of peaks (docs/design/step-backends.md
§13, A′1).
"""

from __future__ import annotations

from typing import NamedTuple

from .._capture import Close, Exact
from .._dispatch import Step


class Params(NamedTuple):
    q_tolerance: float = 0.02
    lr: float = 1e-3
    max_iters: int = 200
    reassign_every: int = 10


STEP = Step(
    "refine_orientations",
    reference="probixi.steps.refine_orientations.reference:refine_orientations",
    backends={"triton": "probixi.steps.refine_orientations.triton"},
    items="frames",
    item_args=("A", "q", "weights"),
    compare=dict(A=Close(), rmsd=Close(), soft_score=Close(), n_indexed=Exact(), indexed=Exact(), hkl=Exact()),
)
