"""Steps, their plans and per-call dispatch (docs/design/step-backends.md §3, §6–§8).

A :class:`Step` has one torch reference and optional kernels, one module per
backend kind. For each device type the :class:`Plan` lists the kernels that may
run, in the policy's order, with the reference last. Per call, each kernel's
``accepts`` says which items it takes; the rest go on down the line. Work that
leaves the plan's first choice is a fallback, handled by the fallback policy
(``warn``: counted and warned about once; ``error``: :class:`FallbackError`
before anything runs).

Importing this module does not import torch.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import itertools
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from .. import _env
from . import _capture, _policy
from ._ragged import Ragged

__all__ = [
    "Accept",
    "Backend",
    "FallbackError",
    "FallbackWarning",
    "ORDER",
    "Plan",
    "REFERENCE",
    "Step",
    "counters",
    "move",
    "reset_counters",
    "since",
]

#: kernel kinds tried on each device type, in order; the reference comes last
ORDER = {"cuda": ("triton",), "cpu": ("rust",), "mps": ("metal",)}
#: what each kernel kind needs from the environment (probixi/_env.py)
NEEDS = {"triton": "triton", "rust": "native", "metal": "mps"}
REFERENCE = "reference"


class FallbackError(RuntimeError):
    """Work left the backend or device the plan prefers, under fallback ``error``."""


class FallbackWarning(UserWarning):
    """Work left the backend or device the plan prefers (fallback ``warn``)."""


class Accept:
    """What a kernel takes of one call: everything, nothing, or some items.

    Built with :meth:`all`, :meth:`none` or :meth:`items`. ``reason`` says why
    the refused items are refused; it keys the fallback counters and warnings.
    """

    __slots__ = ("mask", "reason")

    def __init__(self, mask=None, reason: str = ""):
        self.mask, self.reason = mask, reason

    @staticmethod
    def all() -> "Accept":
        return _ALL

    @staticmethod
    def none(reason: str) -> "Accept":
        return Accept(False, reason)

    @staticmethod
    def items(mask: Sequence[bool], reason: str) -> "Accept":
        """Take the items where ``mask`` is true (a host sequence, one per item)."""
        mask = tuple(bool(m) for m in mask)
        if all(mask):
            return _ALL
        if not any(mask):
            return Accept(False, reason)
        return Accept(mask, reason)

    def __repr__(self) -> str:
        if self.mask is None:
            return "Accept.all()"
        if self.mask is False:
            return f"Accept.none({self.reason!r})"
        return f"Accept.items({sum(self.mask)}/{len(self.mask)}, {self.reason!r})"


_ALL = Accept()


@dataclass(frozen=True)
class Backend:
    """One kernel of a step: its kind and the module with ``run`` (and
    optionally ``accepts`` and ``available``)."""

    kind: str
    module: Any

    def accepts(self, args, kwargs) -> Accept:
        f = getattr(self.module, "accepts", None)
        return f(*args, **kwargs) if f is not None else _ALL


@dataclass(frozen=True)
class Plan:
    """The backends that may run a step on one device type.

    ``kernels`` in order, then the reference. ``excluded`` lists the kernels
    registered for this device that cannot run here, with the reason: each is
    a fallback. ``on_purpose`` is set when the policy chose the reference.
    """

    step: str
    device: str
    kernels: tuple
    excluded: tuple
    on_purpose: bool = False

    def describe(self) -> str:
        chain = " → ".join([*(b.kind for b in self.kernels), REFERENCE])
        notes = [f"{kind}: {why}" for kind, why in self.excluded]
        if self.on_purpose:
            notes.append("reference by policy")
        elif not self.kernels and not self.excluded:
            notes.append("no kernel")
        return chain + (f"   ({'; '.join(notes)})" if notes else "")


# -- counters -------------------------------------------------------------------

_lock = threading.Lock()
_calls: dict = {}  # (step, backend) -> [calls, items, seconds]
_fallbacks: dict = {}  # (step, backend, device, reason) -> items
_warned: set = set()


def _count(step: str, backend: str, items: int, seconds: float) -> None:
    with _lock:
        c = _calls.setdefault((step, backend), [0, 0, 0.0])
        c[0] += 1
        c[1] += items
        c[2] += seconds


def counters() -> dict:
    """A copy of this process's step counters.

    ``calls`` maps ``"step/backend"`` to calls, items and seconds (seconds only
    under ``PROBIXI_STEP_TIMING=1``); ``fallbacks`` lists every
    ``(step, backend, device, reason)`` with the items it sent elsewhere.
    """
    with _lock:
        return dict(
            calls={
                f"{s}/{b}": dict(calls=c[0], items=c[1], seconds=round(c[2], 6))
                for (s, b), c in sorted(_calls.items())
            },
            fallbacks=[
                dict(step=s, backend=b, device=d, reason=r, items=n)
                for (s, b, d, r), n in sorted(_fallbacks.items())
            ],
        )


def since(mark: dict) -> dict:
    """The counters accumulated after ``mark`` (an earlier :func:`counters`)."""
    now = counters()
    calls = {}
    for key, c in now["calls"].items():
        m = mark["calls"].get(key, dict(calls=0, items=0, seconds=0.0))
        d = {k: c[k] - m[k] for k in c}
        if d["calls"]:
            d["seconds"] = round(d["seconds"], 6)
            calls[key] = d
    before = {(f["step"], f["backend"], f["device"], f["reason"]): f["items"] for f in mark["fallbacks"]}
    fallbacks = []
    for f in now["fallbacks"]:
        n = f["items"] - before.get((f["step"], f["backend"], f["device"], f["reason"]), 0)
        if n:
            fallbacks.append(dict(f, items=n))
    return dict(calls=calls, fallbacks=fallbacks)


def reset_counters() -> None:
    """Zero the counters and forget which fallbacks were warned about."""
    with _lock:
        _calls.clear()
        _fallbacks.clear()
        _warned.clear()


def _fallback(step: str, backend: str, device: str, reason: str, items: int, then: str) -> None:
    # apply the fallback policy: raise, or count and warn once per key
    if _policy.current().fallback_for(step) == "error":
        raise FallbackError(
            f"{step}: {backend} on {device} cannot take {items} item(s): {reason} "
            f"(PROBIXI_FALLBACK=error)"
        )
    key = (step, backend, device, reason)
    with _lock:
        _fallbacks[key] = _fallbacks.get(key, 0) + items
        first = key not in _warned
        _warned.add(key)
    if first:
        warnings.warn(
            f"probixi: {step}: {backend} on {device} cannot take every item "
            f"({reason}); those run on {then}. Further cases are counted in the "
            f"step statistics; PROBIXI_FALLBACK=error makes this an error.",
            FallbackWarning,
            stacklevel=4,
        )


# -- arguments --------------------------------------------------------------------


def _device_of(args, kwargs):
    # the device of the first tensor among the arguments (lists one level deep)
    import torch

    for v in itertools.chain(args, kwargs.values()):
        if isinstance(v, torch.Tensor):
            return v.device
        if isinstance(v, Ragged):
            return v.device
        if isinstance(v, (list, tuple)):
            for w in v:
                if isinstance(w, torch.Tensor):
                    return w.device
    return torch.device("cpu")


def _length(v) -> int:
    if isinstance(v, Ragged):
        return len(v)
    if hasattr(v, "shape"):
        return int(v.shape[0])
    return len(v)


def _take(v, idx: list[int]):
    import torch

    if v is None:
        return None
    if isinstance(v, Ragged):
        return v.take(idx)
    if isinstance(v, torch.Tensor):
        return v[torch.tensor(idx, dtype=torch.long).to(v.device, non_blocking=True)]
    return [v[i] for i in idx]


def _merge(parts: list, n: int):
    # parts: (item indices, output) per backend -> one output in item order
    import torch

    first = parts[0][1]
    if first is None:
        return None
    if isinstance(first, tuple) and hasattr(first, "_fields"):
        return type(first)(
            *(_merge([(idx, getattr(o, f)) for idx, o in parts], n) for f in first._fields)
        )
    if isinstance(first, Ragged):
        runs: list = [None] * n
        for idx, o in parts:
            for i, r in zip(idx, o.runs()):
                runs[i] = r
        return Ragged.from_list(runs, like=first.values)
    if isinstance(first, torch.Tensor):
        out = first.new_empty((n, *first.shape[1:]))
        for idx, o in parts:
            out[torch.tensor(idx, dtype=torch.long).to(out.device, non_blocking=True)] = o
        return out
    if isinstance(first, (list, tuple)):
        items: list = [None] * n
        for idx, o in parts:
            for i, x in zip(idx, o):
                items[i] = x
        return items
    raise TypeError(f"cannot merge step outputs of type {type(first).__name__}")


# -- the step -----------------------------------------------------------------------


class Step:
    """A pure pipeline step: one torch reference and optional kernels.

    Parameters
    ----------
    name : str
        The step's name, as in policies (``auto,lift=reference``) and counters.
    reference : str
        ``"module:function"`` of the torch reference; its signature is the
        step's.
    backends : dict, optional
        Kernel kind (``triton``, ``rust``, ``metal``) to the module providing
        ``run``, with the reference's signature, and optionally
        ``accepts(*args, **kwargs) -> Accept`` and ``available() -> str | None``.
    items : str, optional
        What the item axis counts (``frames``, ``peaks``, ``crystals``, ...).
    item_args : tuple of str
        Arguments with one entry per item: sequences, ``Ragged`` or tensors
        with the items along dim 0. Needed for per-item admission.
    compare : dict, optional
        Comparison rule per output field, for :func:`probixi.steps.replay`.
    compare_on : str, optional
        ``"module:function"`` restricting a comparison to the part of the
        output that later steps can use: ``fn(ref, out, args, kwargs) ->
        (ref, out, compared, total)``, items kept and items in all
        (docs/design/step-backends.md §9). Default: compare everything.
    """

    def __init__(
        self,
        name: str,
        *,
        reference: str,
        backends: Optional[dict] = None,
        items: Optional[str] = None,
        item_args: Sequence[str] = (),
        compare: Optional[dict] = None,
        compare_on: Optional[str] = None,
    ):
        self.name = name
        self.items = items
        self.item_args = tuple(item_args)
        self.backends = dict(backends or {})
        self.compare = dict(compare or {})
        self._compare_on = compare_on
        self._reference_path = reference
        self._reference: Optional[Callable] = None
        self._signature: Optional[inspect.Signature] = None
        self._plans: dict = {}

    def __repr__(self) -> str:
        return f"Step({self.name!r}, backends={sorted(self.backends)})"

    def compared(self, ref, out, args=(), kwargs=None):
        """``(ref, out, compared, total)``: the outputs restricted to what is
        compared (``compare_on``), with items kept and items in all; without a
        restriction the outputs whole and both counts None."""
        if self._compare_on is None:
            return ref, out, None, None
        module, _, attr = self._compare_on.partition(":")
        return getattr(importlib.import_module(module), attr)(ref, out, tuple(args), dict(kwargs or {}))

    @property
    def reference(self) -> Callable:
        if self._reference is None:
            module, _, attr = self._reference_path.partition(":")
            self._reference = getattr(importlib.import_module(module), attr)
            self._signature = inspect.signature(self._reference)
        return self._reference

    # -- planning

    def plan(self, device_type: str, policy=None, env=None) -> Plan:
        """The backends that may run this step on ``device_type`` (cached)."""
        policy = policy or _policy.current()
        env = env or _env.current()
        key = (device_type, policy.key(), env)  # the Env itself: an id can be reused
        found = self._plans.get(key)
        if found is not None:
            return found
        if policy.backends_for(self.name) == REFERENCE:
            plan = Plan(self.name, device_type, (), (), on_purpose=True)
        else:
            kernels, excluded = [], []
            for kind in ORDER.get(device_type, ()):
                if kind not in self.backends:
                    continue  # nothing registered: the reference is the plan, not a fallback
                why = env.why_not(NEEDS[kind])
                module = None
                if why is None:
                    try:
                        module = importlib.import_module(self.backends[kind])
                    except Exception as e:  # noqa: BLE001 - any failure is the reason
                        why = f"{self.backends[kind]} does not import: {type(e).__name__}: {e}"
                if why is None and hasattr(module, "available"):
                    why = module.available()
                if why:
                    excluded.append((kind, why))
                else:
                    kernels.append(Backend(kind, module))
            plan = Plan(self.name, device_type, tuple(kernels), tuple(excluded))
        self._plans[key] = plan
        return plan

    # -- calling

    def __call__(self, *args, **kwargs):
        device = _device_of(args, kwargs)
        plan = self.plan(device.type)
        n = self._n_items(args, kwargs)
        # a kernel registered for this device that cannot run here: all items fall back
        for kind, why in plan.excluded:
            _fallback(self.name, kind, device.type, why, n or 1, self._next(plan, None))
        if not plan.kernels:
            return self._run(REFERENCE, None, args, kwargs, n)

        parts: list = []  # (backend, item indices or None for all)
        pending: Optional[list[int]] = None  # None: every item
        sub = (args, kwargs)
        for i, b in enumerate(plan.kernels):
            acc = b.accepts(*sub)
            if acc.mask is None:
                parts.append((b, pending))
                pending = []
                break
            then = self._next(plan, i)
            if acc.mask is False:
                _fallback(self.name, b.kind, device.type, acc.reason, len(pending) if pending is not None else n or 1, then)
                continue
            if n is None:
                raise TypeError(f"{self.name}: per-item admission needs item_args")
            ids = pending if pending is not None else list(range(n))
            if len(acc.mask) != len(ids):
                raise ValueError(f"{self.name}: {b.kind}.accepts gave {len(acc.mask)} flags for {len(ids)} items")
            take = [j for j, m in zip(ids, acc.mask) if m]
            pending = [j for j, m in zip(ids, acc.mask) if not m]
            parts.append((b, take))
            _fallback(self.name, b.kind, device.type, acc.reason, len(pending), then)
            sub = self._split(args, kwargs, pending)
        if pending is None or pending:
            parts.append((None, pending))

        if len(parts) == 1 and parts[0][1] is None:
            b = parts[0][0]
            return self._run(b.kind if b else REFERENCE, b, args, kwargs, n)
        outs = []
        for b, idx in parts:
            if idx is not None and not idx:
                continue
            a, k = self._split(args, kwargs, idx) if idx is not None else (args, kwargs)
            outs.append((idx if idx is not None else list(range(n)), self._run(b.kind if b else REFERENCE, b, a, k, len(idx) if idx is not None else n)))
        return _merge(outs, n)

    def run(self, backend: str, *args, **kwargs):
        """Run one backend directly (``"reference"`` or a kernel kind), without
        a plan, admission or counters: for tests and replay."""
        if backend == REFERENCE:
            return self.reference(*args, **kwargs)
        return importlib.import_module(self.backends[backend]).run(*args, **kwargs)

    def _next(self, plan: Plan, i: Optional[int]) -> str:
        rest = plan.kernels[(i + 1) if i is not None else 0 :]
        return rest[0].kind if rest else REFERENCE

    def _bound(self, args, kwargs) -> inspect.BoundArguments:
        self.reference  # noqa: B018 - resolves the signature
        return self._signature.bind(*args, **kwargs)

    def _n_items(self, args, kwargs) -> Optional[int]:
        if not self.item_args:
            return None
        bound = self._bound(args, kwargs).arguments
        for name in self.item_args:
            v = bound.get(name)
            if v is not None:
                return _length(v)
        return None

    def _split(self, args, kwargs, idx: list[int]):
        bound = self._bound(args, kwargs)
        for name in self.item_args:
            if name in bound.arguments:
                bound.arguments[name] = _take(bound.arguments[name], idx)
        return bound.args, bound.kwargs

    def _run(self, kind: str, backend: Optional[Backend], args, kwargs, n: Optional[int]):
        timing = _capture.timing()
        if timing:
            import torch

            _sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
            _sync()
            t0 = time.perf_counter()
        fn = backend.module.run if backend is not None else self.reference
        out = fn(*args, **kwargs)
        seconds = 0.0
        if timing:
            _sync()
            seconds = time.perf_counter() - t0
        _count(self.name, kind, n if n is not None else 1, seconds)
        _capture.maybe_save(self, kind, args, kwargs, out)
        return out


# -- moving data between devices ---------------------------------------------------------


def _to(x, device):
    import torch

    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, Ragged):
        return Ragged(x.values.to(device), x.offsets.to(device), x.sizes)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(_to(v, device) for v in x))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(x, **{f.name: _to(getattr(x, f.name), device) for f in dataclasses.fields(x)})
    if isinstance(x, (list, tuple)):
        return type(x)(_to(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to(v, device) for k, v in x.items()}
    return x


def move(x, device, *, step: str, reason: str):
    """Move ``x`` (tensors, ``Ragged``, or sequences of them) to ``device``.

    The one way driver code changes device. A move is a fallback (§7): under
    fallback ``error`` it raises :class:`FallbackError`; under ``warn`` it is
    counted, as ``move`` items of ``step``, and warned about once.
    """
    import torch

    device = torch.device(device)
    src = _device_of((x,), {})
    if src.type == device.type and (device.index is None or src.index == device.index):
        return x
    _fallback(step, f"move {src.type}→{device.type}", src.type, reason, 1, device.type)
    return _to(x, device)
