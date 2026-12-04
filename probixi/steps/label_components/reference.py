from __future__ import annotations

from torch import Tensor

from . import Out, check


def label_components(mask: Tensor) -> Out:
    from ...peakfinding.peaks.blobs import label_connected_components

    check(mask)
    labels, count, foreground = label_connected_components(mask, return_foreground=True)
    return Out(labels, count, foreground)
