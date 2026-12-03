"""Pure pipeline steps with one torch reference and optional kernels.

See docs/design/step-backends.md. A step is a pure function over tensors; for
each device type its plan lists the kernels that may run it, then the
reference. The policy (:func:`use_backends`, ``PROBIXI_BACKENDS`` and
``PROBIXI_FALLBACK``) says which backends to prefer and whether a fallback
warns or raises.

Importing this package does not import torch.
"""

from __future__ import annotations

from importlib import import_module

from ._capture import Close, Exact, replay
from ._dispatch import (
    ORDER,
    REFERENCE,
    Accept,
    FallbackError,
    FallbackWarning,
    Plan,
    Step,
    _fallback,
    counters,
    move,
    reset_counters,
    since,
)
from ._policy import Policy, current as current_policy, set_policy, use_backends
from ._ragged import Ragged
from ._registry import STEPS

__all__ = [
    "ORDER",
    "REFERENCE",
    "Accept",
    "Close",
    "Exact",
    "FallbackError",
    "FallbackWarning",
    "Plan",
    "Policy",
    "Ragged",
    "STEPS",
    "Step",
    "all_steps",
    "check",
    "counters",
    "current_policy",
    "get",
    "move",
    "plan",
    "replay",
    "report",
    "reset_counters",
    "set_policy",
    "since",
    "use_backends",
]


def get(name: str) -> Step:
    """The registered step ``name``."""
    try:
        module = STEPS[name]
    except KeyError:
        raise KeyError(f"no step {name!r}; registered: {', '.join(sorted(STEPS))}") from None
    return import_module(module).STEP


def all_steps() -> list[Step]:
    return [get(name) for name in sorted(STEPS)]


def plan(device_type: str) -> dict[str, Plan]:
    """Every step's plan on ``device_type`` under the current policy."""
    return {s.name: s.plan(device_type) for s in all_steps()}


def report(device_type: str) -> str:
    """The plans as a table, one step per line."""
    plans = plan(device_type)
    width = max(len(n) for n in plans) + 2
    lines = [f"backends on {device_type} ({current_policy()})"]
    lines += [f"{name:<{width}}{p.describe()}" for name, p in plans.items()]
    return "\n".join(lines)


def check(device) -> dict[str, Plan]:
    """Resolve every step's plan for ``device`` when a pipeline starts.

    A kernel registered for the device that cannot run here is a fallback:
    under ``PROBIXI_FALLBACK=error`` this raises :class:`FallbackError` before
    any data is read; under ``warn`` it warns once.
    """
    device_type = getattr(device, "type", str(device))
    plans = plan(device_type)
    for name, p in plans.items():
        for kind, why in p.excluded:
            _fallback(name, kind, device_type, why, 0, REFERENCE)
    return plans
