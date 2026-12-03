"""Which backends to prefer, and what to do when work cannot run there.

Two settings, kept apart (docs/design/step-backends.md §7):

- backends: ``auto`` (the plan's order) or ``reference``, with per-step
  overrides, e.g. ``auto,integrate=reference``;
- fallback: ``warn`` (default) or ``error``, with per-step overrides, e.g.
  ``warn,refine_orientations=error``.

Both come from ``PROBIXI_BACKENDS`` and ``PROBIXI_FALLBACK``, or from the
legacy ``PROBIXI_ENGINE`` (``auto``, ``reference`` or ``accelerated``), and can
be set for a block with :func:`use_backends`. This module imports neither torch
nor Triton.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator, Optional

BACKENDS = ("auto", "reference")
FALLBACKS = ("warn", "error")


def _parse(text: str, allowed: tuple[str, ...], what: str) -> tuple[str, dict[str, str]]:
    # "auto,integrate=reference" -> ("auto", {"integrate": "reference"})
    default, steps = None, {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, eq, value = part.partition("=")
        value = value.strip() if eq else name.strip()
        if value not in allowed:
            raise ValueError(f"{what}: {value!r} is not one of {', '.join(allowed)}")
        if eq:
            steps[name.strip()] = value
        else:
            default = value
    return default or allowed[0], steps


@dataclass(frozen=True)
class Policy:
    """The backend and fallback settings in force.

    Attributes
    ----------
    backends : {'auto', 'reference'}
        ``auto`` runs the plan's order; ``reference`` runs the torch reference.
    fallback : {'warn', 'error'}
        What happens when work leaves the backend or device the plan prefers.
    step_backends, step_fallback : dict
        Per-step overrides of the two.
    """

    backends: str = "auto"
    fallback: str = "warn"
    step_backends: dict = field(default_factory=dict)
    step_fallback: dict = field(default_factory=dict)

    def backends_for(self, step: str) -> str:
        return self.step_backends.get(step, self.backends)

    def fallback_for(self, step: str) -> str:
        return self.step_fallback.get(step, self.fallback)

    def key(self) -> tuple:
        # hashable identity, for the plan cache
        return (
            self.backends,
            self.fallback,
            tuple(sorted(self.step_backends.items())),
            tuple(sorted(self.step_fallback.items())),
        )

    @classmethod
    def parse(cls, backends: str = "auto", fallback: Optional[str] = None) -> "Policy":
        """A policy from the two settings' text; ``strict`` is ``auto`` with
        fallback ``error`` unless ``fallback`` says otherwise."""
        backends, fallback = _strict(backends, fallback)
        b, sb = _parse(backends, BACKENDS, "backends")
        f, sf = _parse(fallback or "warn", FALLBACKS, "fallback")
        return cls(b, f, sb, sf)

    def engine(self, name: Optional[str] = None) -> str:
        """The legacy ``Engine`` value this policy means for kernel ``name``."""
        if (self.backends_for(name) if name else self.backends) == "reference":
            return "reference"
        return "accelerated" if (self.fallback_for(name) if name else self.fallback) == "error" else "auto"


def _strict(backends: str, fallback: Optional[str]) -> tuple[str, Optional[str]]:
    # "strict[,overrides]" -> "auto[,overrides]" with fallback "error" unless given
    head, _, rest = backends.partition(",")
    if head.strip() == "strict":
        return "auto" + ("," + rest if rest else ""), fallback or "error"
    return backends, fallback


# Legacy PROBIXI_ENGINE / Engine values
_ENGINE_ALIASES = {
    "auto": ("auto", "warn"),
    "reference": ("reference", "warn"),
    "accelerated": ("auto", "error"),
    "strict": ("auto", "error"),
}


def _from_environment() -> Policy:
    engine = os.environ.get("PROBIXI_ENGINE", "auto")
    if engine not in _ENGINE_ALIASES:
        raise ValueError(f"PROBIXI_ENGINE: {engine!r} is not one of {', '.join(_ENGINE_ALIASES)}")
    backends, fallback = _ENGINE_ALIASES[engine]
    backends = os.environ.get("PROBIXI_BACKENDS", backends)
    if "PROBIXI_BACKENDS" in os.environ:
        fallback = None  # a strict PROBIXI_BACKENDS sets its own fallback
    return Policy.parse(backends, os.environ.get("PROBIXI_FALLBACK", fallback))


_policy: ContextVar[Policy] = ContextVar("probixi_policy", default=_from_environment())


def current() -> Policy:
    """The policy in force in this context."""
    return _policy.get()


@contextmanager
def use_backends(
    backends: Optional[str] = None, fallback: Optional[str] = None
) -> Iterator[Policy]:
    """Set the backend and fallback policy for the enclosed block.

    Parameters
    ----------
    backends : str, optional
        ``auto``, ``reference`` or ``strict`` (``auto`` with fallback
        ``error``), with per-step overrides such as ``auto,integrate=reference``.
        Unchanged when None.
    fallback : str, optional
        ``warn`` or ``error``, with per-step overrides. Unchanged when None.

    Notes
    -----
    The policy is read when a step is called, so a lazy stream must be consumed
    inside the block. Works as a decorator too.
    """
    token = _policy.set(_combine(_policy.get(), backends, fallback))
    try:
        yield _policy.get()
    finally:
        _policy.reset(token)


def _combine(old: Policy, backends: Optional[str], fallback: Optional[str]) -> Policy:
    # old with whichever of the two settings is given replaced
    b, sb = old.backends, dict(old.step_backends)
    f, sf = old.fallback, dict(old.step_fallback)
    if backends is not None:
        backends, fallback = _strict(backends, fallback)
        b, sb = _parse(backends, BACKENDS, "backends")
    if fallback is not None:
        f, sf = _parse(fallback, FALLBACKS, "fallback")
    return Policy(b, f, sb, sf)


def set_policy(backends: Optional[str] = None, fallback: Optional[str] = None) -> Policy:
    """Set the policy for the rest of this context, for entry points such as the
    CLI, and export it to ``PROBIXI_BACKENDS`` and ``PROBIXI_FALLBACK`` so that
    spawned workers start under it. Library code uses :func:`use_backends`."""
    policy = _combine(_policy.get(), backends, fallback)
    _policy.set(policy)
    os.environ.pop("PROBIXI_ENGINE", None)
    os.environ["PROBIXI_BACKENDS"] = ",".join(
        [policy.backends, *(f"{k}={v}" for k, v in sorted(policy.step_backends.items()))]
    )
    os.environ["PROBIXI_FALLBACK"] = ",".join(
        [policy.fallback, *(f"{k}={v}" for k, v in sorted(policy.step_fallback.items()))]
    )
    return policy
