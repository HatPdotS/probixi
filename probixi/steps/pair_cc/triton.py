from __future__ import annotations

from torch import Tensor

from . import Out, Params

DEVICE = "cuda"


def run(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Out:
    from ...kernels.ambigator import pair_cc

    return Out(*pair_cc(offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners, params.n_groups))
