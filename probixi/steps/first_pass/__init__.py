"""first_pass: each frame's first candidate that passed.

``first_pass(passed) -> Out(col, hit)``

The select half of speculate and select (docs/design/pure-cores.md): the
candidates of a chunk are checked at once, in rank order, and each frame takes
its first that passed.

- ``passed`` (F, R) bool: candidate ``c`` of frame ``f`` passed.
- ``col`` (F,) int64: the first ``c`` where ``passed[f, c]``; 0 where none did.
- ``hit`` (F,) bool: whether any did.

Items are frames. Exact on every backend; the kernels take bool.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    from torch import Tensor


class Out(NamedTuple):
    col: "Tensor"
    hit: "Tensor"


def check(passed) -> None:
    """Raise ValueError unless ``passed`` is (F, R)."""
    if passed.dim() != 2:
        raise ValueError(f"first_pass: passed must be (F, R), not {tuple(passed.shape)}")


def refusal(passed) -> Optional[str]:
    """Why the kernels cannot take ``passed`` (dtype), or None."""
    import torch

    if passed.dtype != torch.bool:
        return f"passed of {passed.dtype}: the kernels take bool"
    return None


STEP = Step(
    "first_pass",
    reference="probixi.steps.first_pass.reference:first_pass",
    backends={"triton": "probixi.steps.first_pass.triton", "rust": "probixi.steps.first_pass.rust"},
    items="frames",
    item_args=("passed",),
    compare=dict(col=Exact(), hit=Exact()),
)
