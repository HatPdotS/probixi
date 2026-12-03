"""clean_frames: the data cleaning step at load.

``clean_frames(frames, below, above, equal, fill, params) -> Out(frames, ok)``

Every frame is tested against the geometry's value flags (CrystFEL's
``flag_lessthan``, ``flag_morethan``, ``flag_equal``) and for non-finite values,
right after it is decoded and before anything is fitted to it. A detector marks
missing or broken data with such values (a JUNGFRAU module without data reads
-32768); a pixel that fails is missing in that frame.

- ``frames`` (B, H, W): as decoded (any real or integer dtype).
- ``below`` (H, W): a pixel is missing where its value is below this
  (``flag_lessthan``; -inf for no test).
- ``above`` (H, W): missing where above this (``flag_morethan``; +inf for none).
- ``equal`` (E, H, W): missing where equal to any of these (``flag_equal``; NaN
  for none). E may be 0.
- ``fill`` (H, W) or None: the value a missing pixel takes (the file's per-pixel
  reference level, ``fit_batch``); None keeps the frame's values.
- ``Out.frames`` (B, H, W) in ``params.dtype``; ``Out.ok`` (B, H, W) bool,
  False where the pixel is missing.

The tests compare in float64 for 32- and 64-bit inputs, so that a flag on a
large integer (0xFFFFFFFF) is exact, else in float32. Items are frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, NamedTuple, Optional

from .._capture import Exact
from .._dispatch import Step

if TYPE_CHECKING:
    import torch
    from torch import Tensor


class Params(NamedTuple):
    #: dtype of the cleaned frames: "float32" or "float64"
    dtype: str = "float32"


class Out(NamedTuple):
    frames: "Tensor"
    ok: "Tensor"


def compare_dtype(frames: "Tensor") -> "torch.dtype":
    """The dtype the tests compare in: float64 for 32- and 64-bit inputs."""
    import torch

    wide = (torch.int32, torch.int64, torch.uint32, torch.uint64, torch.float64)
    return torch.float64 if frames.dtype in wide else torch.float32


def flag_maps(
    flags: Iterable[tuple], frame_size: tuple[int, int], device=None
) -> tuple["Tensor", "Tensor", "Tensor"]:
    """``below, above, equal`` from geometry value flags ``(rows, cols, key, value)``
    (``Probixi._value_flags``): the tightest bound where flags overlap, one
    equal-map per distinct value."""
    import torch

    H, W = frame_size
    below = torch.full((H, W), -torch.inf, dtype=torch.float64)
    above = torch.full((H, W), torch.inf, dtype=torch.float64)
    equal: dict[float, torch.Tensor] = {}
    for rows, cols, key, value in flags:
        v = float(value)
        if key == "flag_lessthan":
            below[rows, cols] = below[rows, cols].clamp_min(v)
        elif key == "flag_morethan":
            above[rows, cols] = above[rows, cols].clamp_max(v)
        elif key == "flag_equal":
            m = equal.setdefault(v, torch.full((H, W), torch.nan, dtype=torch.float64))
            m[rows, cols] = v
        else:
            raise ValueError(f"unknown value flag {key!r}")
    eq = torch.stack(list(equal.values())) if equal else torch.empty((0, H, W), dtype=torch.float64)
    return below.to(device), above.to(device), eq.to(device)


def check(frames, below, above, equal, fill) -> None:
    if frames.ndim != 3:
        raise ValueError(f"frames must be (B, H, W), got {tuple(frames.shape)}")
    hw = tuple(frames.shape[1:])
    for name, t in (("below", below), ("above", above), ("fill", fill)):
        if t is not None and tuple(t.shape) != hw:
            raise ValueError(f"{name} must be {hw}, got {tuple(t.shape)}")
    if equal.ndim != 3 or tuple(equal.shape[1:]) != hw:
        raise ValueError(f"equal must be (E, {hw[0]}, {hw[1]}), got {tuple(equal.shape)}")


STEP = Step(
    "clean_frames",
    reference="probixi.steps.clean_frames.reference:clean_frames",
    backends={"triton": "probixi.steps.clean_frames.triton", "rust": "probixi.steps.clean_frames.rust"},
    items="frames",
    item_args=("frames",),
    compare=dict(frames=Exact(), ok=Exact()),
)
