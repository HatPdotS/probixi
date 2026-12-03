from contextlib import contextmanager
from enum import Enum
from functools import lru_cache
from importlib import import_module

__all__ = ["Engine", "use_engine"]


class Engine(Enum):
    """Backend policy for the optional Triton and nvCOMP kernels.

    ``AUTO`` uses an accelerated kernel wherever the inputs support one,
    ``REFERENCE`` uses the torch implementation everywhere, and ``ACCELERATED``
    raises ``RuntimeError`` where no accelerated kernel applies.

    These are aliases of the step policy (:func:`probixi.steps.use_backends`):
    ``AUTO`` is backends ``auto`` with fallback ``warn``, ``REFERENCE`` is
    backends ``reference``, and ``ACCELERATED`` (also ``"strict"``) is ``auto``
    with fallback ``error``.
    """

    AUTO = "auto"
    REFERENCE = "reference"
    ACCELERATED = "accelerated"

    @classmethod
    def _missing_(cls, value):
        return cls.ACCELERATED if value == "strict" else None


class _EngineView:
    # the legacy engine, read off the step policy (probixi/steps/_policy.py)
    def get(self, name=None):
        from ..steps._policy import current

        return Engine(current().engine(name))


_engine = _EngineView()


@contextmanager
def use_engine(engine):
    """Select a backend for the enclosed block or decorated function.

    Parameters
    ----------
    engine : Engine or {'auto', 'reference', 'accelerated', 'strict'}
        Backend policy. The previous policy is restored on exit, including exit
        by an exception.

    Notes
    -----
    The same as :func:`probixi.steps.use_backends` with the settings
    :class:`Engine` stands for. The policy is read when a kernel is dispatched,
    so a lazy frame iterator or stream must also be consumed inside the block.
    :meth:`probixi.Probixi.calibrate` runs under the caller's policy, or under
    ``REFERENCE`` when ``Probixi.accelerated_calibration`` is False.
    """
    from ..steps._policy import _ENGINE_ALIASES, use_backends

    backends, fallback = _ENGINE_ALIASES[Engine(engine).value]
    with use_backends(backends, fallback):
        yield


@lru_cache(None)
def _module(name):
    # None when Triton or another dependency of the kernel module is missing
    try:
        return import_module(f"{__name__}.{name}")
    except ImportError:
        return None


def select(name, supported):
    # kernel module, or None for the torch reference, for code that is not yet a
    # pure step (probixi/steps). Policy overrides apply under the kernel's name;
    # under fallback "error" (ACCELERATED) a site without a kernel raises.
    engine = _engine.get(name)
    if engine is Engine.REFERENCE:
        return None
    module = _module(name) if supported else None
    if module is None and engine is Engine.ACCELERATED:
        from ..steps._dispatch import FallbackError

        raise FallbackError(
            f"{name}: accelerated backend unavailable or unsupported inputs"
        )
    return module


def tensor_key(t):
    # valid while the caller holds t; a freed tensor's id() can be reused
    version = object() if t.is_inference() else t._version  # inference: never matches
    return (id(t), version, t.device, t.dtype, tuple(t.shape))
