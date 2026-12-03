"""Ragged tensors: one variable-length run per item (docs/design/step-backends.md §4)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["Ragged"]


class Ragged:
    """``values`` ``(total, ...)`` cut into ``n`` runs by ``offsets`` ``(n + 1,)``.

    A ``Ragged`` built from sizes the host knows keeps them in ``sizes``, which
    is what admission reads; one whose sizes the device computed has
    ``sizes = None`` until the driver fetches them (:meth:`host`), its one sync.

    Parameters
    ----------
    values : Tensor
        The runs, concatenated along dim 0.
    offsets : Tensor
        ``(n + 1,)`` int64 on the device of ``values``: run ``i`` is
        ``values[offsets[i]:offsets[i + 1]]``.
    sizes : sequence of int, optional
        The run lengths, when the host knows them.
    """

    __slots__ = ("values", "offsets", "sizes")

    def __init__(self, values: "Tensor", offsets: "Tensor", sizes: Optional[Sequence[int]] = None):
        if offsets.ndim != 1 or offsets.numel() < 1:
            raise ValueError("offsets must be (n + 1,)")
        if sizes is not None:
            sizes = tuple(int(s) for s in sizes)
            if len(sizes) != offsets.numel() - 1:
                raise ValueError("sizes must have one entry per run")
        self.values, self.offsets, self.sizes = values, offsets, sizes

    @classmethod
    def from_list(cls, runs: Sequence["Tensor"], like: Optional["Tensor"] = None) -> "Ragged":
        """Concatenate ``runs``; the sizes stay on the host."""
        import torch

        sizes = [len(r) for r in runs]
        if runs:
            values = torch.cat(list(runs))
        elif like is not None:
            values = like.new_empty((0, *like.shape[1:]))
        else:
            raise ValueError("an empty Ragged needs `like` for its dtype and device")
        return cls(values, cls._offsets(sizes, values.device), sizes)

    @classmethod
    def from_sizes(cls, values: "Tensor", sizes: Sequence[int]) -> "Ragged":
        """Cut ``values`` into runs of host-known ``sizes``."""
        sizes = [int(s) for s in sizes]
        if sum(sizes) != values.shape[0]:
            raise ValueError("sizes must add up to len(values)")
        return cls(values, cls._offsets(sizes, values.device), sizes)

    @staticmethod
    def _offsets(sizes: Sequence[int], device) -> "Tensor":
        import itertools

        import torch

        # host to device without waiting for the stream; on MPS a non-blocking copy
        # reads its source after the temporary is freed, so there it blocks
        return torch.tensor([0, *itertools.accumulate(sizes)], dtype=torch.int64).to(
            device, non_blocking=torch.device(device).type == "cuda"
        )

    def __len__(self) -> int:
        return self.offsets.numel() - 1

    @property
    def device(self):
        return self.values.device

    def host(self) -> "Ragged":
        """This ``Ragged`` with its sizes on the host: one sync when they are not."""
        if self.sizes is not None:
            return self
        sizes = (self.offsets[1:] - self.offsets[:-1]).tolist()
        return Ragged(self.values, self.offsets, sizes)

    def runs(self) -> list["Tensor"]:
        """The runs as views of ``values``."""
        sizes = self.host().sizes
        return list(self.values.split(list(sizes))) if sizes else []

    def take(self, items: Sequence[int]) -> "Ragged":
        """The runs ``items``, in that order (needs the host sizes)."""
        runs = self.runs()
        return Ragged.from_list([runs[i] for i in items], like=self.values)

    def __repr__(self) -> str:
        return (
            f"Ragged(n={len(self)}, values={tuple(self.values.shape)}, "
            f"dtype={self.values.dtype}, device={self.values.device}, "
            f"sizes={'host' if self.sizes is not None else 'device'})"
        )
