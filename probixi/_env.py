"""What this process can run: ``probixi.env``.

A snapshot of the machine and the installed backends (docs/design/
step-backends.md §6). Cheap facts are read when the snapshot is made; probes
that cost time or initialise a device run the first time a backend kind is
asked about, and their answer is kept. Importing this module imports neither
torch nor Triton.

Tests simulate a machine with :func:`use_env`, for example
``use_env(Env(triton="not installed"))``.
"""

from __future__ import annotations

import os
import platform
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import metadata
from typing import Iterator, Optional

__all__ = ["Env", "KINDS", "current", "env", "use_env"]

#: what a backend kind needs: the device it runs on and the probe that says why not
KINDS = ("cuda", "triton", "nvcomp", "native", "mps")


def _version(dist: str) -> Optional[str]:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))  # the allocation, not the node
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def _probe_cuda() -> Optional[str]:
    import torch

    if not torch.cuda.is_available():
        return "no CUDA device"
    return None


def _probe_triton() -> Optional[str]:
    # import, then compile and run one trivial kernel: catches a missing ptxas
    # or an unsupported GPU, not only a missing package
    why = _probe_cuda()
    if why:
        return why
    try:
        import torch

        from .kernels._probe import add_one
    except Exception as e:  # noqa: BLE001 - any failure to load is the reason
        return f"Triton does not import: {type(e).__name__}: {e}"
    try:
        x = torch.zeros(4, device="cuda")
        if add_one(x).tolist() != [1.0] * 4:
            return "Triton's test kernel gave a wrong result"
    except Exception as e:  # noqa: BLE001
        return f"Triton's test kernel failed: {type(e).__name__}: {e}"
    return None


def _probe_nvcomp() -> Optional[str]:
    why = _probe_cuda()
    if why:
        return why
    try:
        from .kernels.decode import library
    except Exception as e:  # noqa: BLE001
        return f"the decode kernels do not import: {type(e).__name__}: {e}"
    return None if library() is not None else "nvCOMP 5.x CUDA library is not installed"


def _probe_native() -> Optional[str]:
    try:
        import probixi_native  # noqa: F401
    except ImportError:
        return "probixi_native is not installed"
    except Exception as e:  # noqa: BLE001
        return f"probixi_native does not import: {type(e).__name__}: {e}"
    return None


def _probe_mps() -> Optional[str]:
    import torch

    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        return "no MPS device"
    from .probixi import mps_is_usable

    return None if mps_is_usable() else "MPS cannot run torch.linalg.inv"


_PROBES = {
    "cuda": _probe_cuda,
    "triton": _probe_triton,
    "nvcomp": _probe_nvcomp,
    "native": _probe_native,
    "mps": _probe_mps,
}


class Env:
    """Snapshot of what this process can run.

    Parameters
    ----------
    **known : str or None
        Answers fixed in advance, by kind (``cuda``, ``triton``, ``nvcomp``,
        ``native``, ``mps``): None for available, else the reason it is not.
        Kinds not given are probed on first use. Tests use this to simulate a
        machine.
    """

    def __init__(self, **known: Optional[str]):
        unknown = set(known) - set(KINDS)
        if unknown:
            raise ValueError(f"unknown backend kinds: {', '.join(sorted(unknown))}")
        self._answers: dict[str, Optional[str]] = dict(known)
        self.arch = platform.machine()
        self.cpus = _cpus()
        self.torch = _version("torch")
        self.triton = _version("triton")

    def why_not(self, kind: str) -> Optional[str]:
        """Why backend ``kind`` cannot run here, or None when it can."""
        if kind not in self._answers:
            if kind not in _PROBES:
                raise ValueError(f"unknown backend kind {kind!r}")
            self._answers[kind] = _PROBES[kind]()
        return self._answers[kind]

    def available(self, kind: str) -> bool:
        return self.why_not(kind) is None

    def describe(self) -> dict:
        """The facts, and the answers probed so far, for run metadata."""
        return dict(
            arch=self.arch,
            cpus=self.cpus,
            torch=self.torch,
            triton=self.triton,
            backends={k: v or "available" for k, v in sorted(self._answers.items())},
        )

    def __repr__(self) -> str:
        probed = ", ".join(f"{k}={'ok' if v is None else v!r}" for k, v in sorted(self._answers.items()))
        return (
            f"Env(arch={self.arch!r}, cpus={self.cpus}, torch={self.torch!r}, "
            f"triton={self.triton!r}{', ' + probed if probed else ''})"
        )


env = Env()

_current: ContextVar[Env] = ContextVar("probixi_env", default=env)


def current() -> Env:
    """The environment dispatch uses in this context."""
    return _current.get()


@contextmanager
def use_env(e: Env) -> Iterator[Env]:
    """Dispatch against ``e`` instead of this machine inside the block."""
    token = _current.set(e)
    try:
        yield e
    finally:
        _current.reset(token)
