"""The Rust (CPU) backend's shared pieces: the protocol and the thread count.

Each step's ``rust.py`` calls ``probixi_native`` with C-contiguous numpy views
of CPU tensors (no copies) and wraps the results with ``torch.from_numpy``.
"""

from __future__ import annotations

import os
from typing import Optional

#: the probixi_native protocol this probixi speaks (native/src/lib.rs PROTOCOL)
PROTOCOL = 1


def why_not() -> Optional[str]:
    """Why ``probixi_native`` cannot be used, or None."""
    try:
        import probixi_native
    except ImportError:
        return "probixi_native is not installed"
    except Exception as e:  # noqa: BLE001
        return f"probixi_native does not import: {type(e).__name__}: {e}"
    found = getattr(probixi_native, "PROTOCOL", None)
    if found != PROTOCOL:
        return f"probixi_native speaks protocol {found}, probixi needs {PROTOCOL}"
    return None


def threads() -> int:
    """Threads per native call: PROBIXI_NATIVE_THREADS, else this process's CPUs."""
    value = os.environ.get("PROBIXI_NATIVE_THREADS")
    if value:
        return max(1, int(value))
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def has(name: str) -> Optional[str]:
    """None if ``probixi_native`` has function ``name``, else why not."""
    why = why_not()
    if why:
        return why
    import probixi_native

    return None if hasattr(probixi_native, name) else f"probixi_native has no {name}"
