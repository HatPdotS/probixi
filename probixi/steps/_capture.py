"""Capture real step calls, replay them through every backend, and compare
(docs/design/step-backends.md §8, §9).

Capture is switched on by the environment, read once per process:

- ``PROBIXI_CAPTURE=DIR``: save calls to ``DIR/<step>/<pid>-<n>.pt``;
- ``PROBIXI_CAPTURE_STEPS=a,b``: only these steps (default: all);
- ``PROBIXI_CAPTURE_EVERY=N``: every N-th call of each step (default 1).
  A counter, not a random draw, so capturing never touches an RNG.

``PROBIXI_STEP_TIMING=1`` synchronises the device around every step and adds
the time to the step counters.

Comparison rules in this phase: :class:`Close` (rtol 1e-4, atol 1e-4 times the
reference field's RMS) and :class:`Exact`. The tie and symmetry rules of §9
are phase C; until then a discrete field is compared exactly and every
disagreement is reported, not judged.
"""

from __future__ import annotations

import dataclasses
import glob
import os
import threading
from typing import Optional

__all__ = ["Close", "Exact", "configure", "replay"]

_lock = threading.Lock()
_config: Optional[dict] = None
_seen: dict = {}


def configure(
    directory: Optional[str] = None,
    steps: Optional[str] = None,
    every: int = 1,
    timing: Optional[bool] = None,
) -> None:
    """Set capture and timing in-process (the environment's settings otherwise)."""
    global _config
    _config = dict(
        directory=directory,
        steps=set(s.strip() for s in steps.split(",") if s.strip()) if steps else None,
        every=max(1, int(every)),
        timing=bool(timing),
    )
    _seen.clear()


def _settings() -> dict:
    if _config is None:
        configure(
            os.environ.get("PROBIXI_CAPTURE") or None,
            os.environ.get("PROBIXI_CAPTURE_STEPS") or None,
            int(os.environ.get("PROBIXI_CAPTURE_EVERY", "1")),
            os.environ.get("PROBIXI_STEP_TIMING", "") not in ("", "0"),
        )
    return _config


def timing() -> bool:
    return _settings()["timing"]


def _cpu(x):
    import torch

    from ._ragged import Ragged

    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, Ragged):
        return Ragged(x.values.detach().cpu(), x.offsets.cpu(), x.sizes)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(_cpu(v) for v in x))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(x, **{f.name: _cpu(getattr(x, f.name)) for f in dataclasses.fields(x)})
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    return x


def maybe_save(step, backend: str, args, kwargs, out) -> None:
    s = _settings()
    if not s["directory"] or (s["steps"] is not None and step.name not in s["steps"]):
        return
    with _lock:
        n = _seen.get(step.name, 0)
        _seen[step.name] = n + 1
    if n % s["every"]:
        return
    import torch

    from ._dispatch import _device_of

    folder = os.path.join(s["directory"], step.name)
    os.makedirs(folder, exist_ok=True)
    record = dict(
        step=step.name,
        backend=backend,
        device=str(_device_of(args, kwargs)),
        args=_cpu(list(args)),
        kwargs=_cpu(dict(kwargs)),
        out=_cpu(out),
    )
    path = os.path.join(folder, f"{os.getpid()}-{n:07d}.pt")
    torch.save(record, path + ".tmp")
    os.replace(path + ".tmp", path)


# -- comparison ------------------------------------------------------------------


class Close:
    """Floats agree to ``rtol``, with ``atol = atol_rms`` times the reference
    field's RMS in that call."""

    def __init__(self, rtol: float = 1e-4, atol_rms: float = 1e-4):
        self.rtol, self.atol_rms = rtol, atol_rms

    def __call__(self, ref, out) -> dict:
        import torch

        r, o = ref.double(), out.double()
        if r.shape != o.shape:
            return dict(rule="close", n=r.numel(), failed=r.numel(), note=f"shape {tuple(o.shape)} != {tuple(r.shape)}")
        both_nan = torch.isnan(r) & torch.isnan(o)
        finite = torch.isfinite(r)
        rms = float(r[finite].square().mean().sqrt()) if finite.any() else 0.0
        tol = self.rtol * r.abs() + self.atol_rms * rms
        err = torch.where(both_nan, torch.zeros_like(r), (o - r).abs())
        ratio = torch.where(tol > 0, err / tol, torch.where(err > 0, torch.inf, 0.0))
        ratio = torch.nan_to_num(ratio, nan=torch.inf)
        flat = ratio.flatten()
        return dict(
            rule="close",
            n=int(flat.numel()),
            failed=int((flat > 1).sum()),
            max_of_tol=float(flat.max()) if flat.numel() else 0.0,
            p99_of_tol=_quantile(flat, 0.99) if flat.numel() else 0.0,
        )


def _quantile(flat, q: float) -> float:
    # torch.quantile, which refuses more than 2**24 values (a stack of frames)
    n = flat.numel()
    if n <= 1 << 24:
        return float(flat.quantile(q))
    pos = q * (n - 1)
    lo = int(pos)
    a = float(flat.kthvalue(lo + 1).values)
    b = float(flat.kthvalue(min(lo + 2, n)).values) if pos > lo else a
    return a + (pos - lo) * (b - a)


class Exact:
    """Values agree exactly (sizes, counts, and in this phase discrete fields)."""

    def __call__(self, ref, out) -> dict:
        if ref.shape != out.shape:
            return dict(rule="exact", n=ref.numel(), failed=ref.numel(), note=f"shape {tuple(out.shape)} != {tuple(ref.shape)}")
        bad = ref != out
        return dict(rule="exact", n=int(ref.numel()), failed=int(bad.sum()))


def _fields(x, prefix: str = ""):
    # flatten an output into (field name, tensor), items of a list sharing a name
    import torch

    from ._ragged import Ragged

    if isinstance(x, torch.Tensor):
        yield prefix or "out", x
    elif isinstance(x, Ragged):
        yield prefix or "out", x.values
    elif isinstance(x, tuple) and hasattr(x, "_fields"):
        for f in x._fields:
            yield from _fields(getattr(x, f), f"{prefix}.{f}" if prefix else f)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            yield from _fields(getattr(x, f.name), f"{prefix}.{f.name}" if prefix else f.name)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _fields(v, prefix)


def compare(ref, out, rules: dict) -> dict:
    """Per field: the rule, items compared, failures and the error as a fraction
    of the tolerance; list items are pooled by field name."""
    report: dict = {}
    pairs = list(zip(_fields(ref), _fields(out)))
    for (name, r), (name_o, o) in pairs:
        if name != name_o:
            raise ValueError(f"outputs differ in structure at {name} / {name_o}")
        rule = rules.get(name.split(".")[-1]) or (Close() if r.is_floating_point() else Exact())
        res = rule(r, o)
        acc = report.setdefault(name, dict(rule=res["rule"], n=0, failed=0))
        acc["n"] += res["n"]
        acc["failed"] += res["failed"]
        for k in ("max_of_tol", "p99_of_tol"):
            if k in res:
                acc[k] = max(acc.get(k, 0.0), res[k])
        if "note" in res:
            acc["note"] = res["note"]
    if len(list(_fields(ref))) != len(list(_fields(out))):
        report["_structure"] = dict(rule="exact", n=1, failed=1, note="different number of fields")
    return report


def compare_step(step, ref, out, args=(), kwargs=None) -> dict:
    """:func:`compare` under ``step``'s rules, on the part of the output the
    step compares (``Step.compare_on``); then a ``_compared`` entry gives the
    items kept (``compared``) of all (``n``)."""
    ref, out, kept, total = step.compared(ref, out, args, kwargs)
    report = compare(ref, out, step.compare)
    if total is not None:
        report["_compared"] = dict(rule="subset", n=int(total), compared=int(kept), failed=0)
    return report


def replay(directory: str, step: str, backends=None, device=None) -> dict:
    """Run captured calls of ``step`` through the reference and each backend.

    Parameters
    ----------
    directory : str
        The capture directory (``PROBIXI_CAPTURE``).
    step : str
        The step's name.
    backends : list of str, optional
        Kernel kinds to replay; default: every kind registered for the device.
    device : str, optional
        Where to run; default: where each call was captured.

    Returns
    -------
    dict
        Per backend: calls replayed, calls refused (by ``accepts``) with the
        reasons, and the per-field comparison with the reference.
    """
    import torch

    from . import get
    from ._dispatch import NEEDS, ORDER, _to

    s = get(step)
    files = sorted(glob.glob(os.path.join(directory, step, "*.pt")))
    result: dict = {}
    for path in files:
        rec = torch.load(path, weights_only=False)
        dev = torch.device(device or rec["device"])
        args, kwargs = _to(rec["args"], dev), _to(rec["kwargs"], dev)
        ref = s.run("reference", *args, **kwargs)
        kinds = backends if backends is not None else [k for k in ORDER.get(dev.type, ()) if k in s.backends]
        for kind in kinds:
            r = result.setdefault(kind, dict(calls=0, refused={}, fields={}))
            from .. import _env

            why = _env.current().why_not(NEEDS[kind])
            if why:
                r["refused"][why] = r["refused"].get(why, 0) + 1
                continue
            module = __import__(s.backends[kind], fromlist=["run"])
            acc = module.accepts(*args, **kwargs) if hasattr(module, "accepts") else None
            if acc is not None and acc.mask is not None:
                r["refused"][acc.reason] = r["refused"].get(acc.reason, 0) + 1
                continue
            out = module.run(*args, **kwargs)
            r["calls"] += 1
            for name, res in compare_step(s, ref, out, args, kwargs).items():
                acc_f = r["fields"].setdefault(name, dict(rule=res["rule"], n=0, failed=0))
                acc_f["n"] += res["n"]
                acc_f["failed"] += res["failed"]
                if "compared" in res:
                    acc_f["compared"] = acc_f.get("compared", 0) + res["compared"]
                for k in ("max_of_tol", "p99_of_tol"):
                    if k in res:
                        acc_f[k] = max(acc_f.get(k, 0.0), res[k])
    return result
