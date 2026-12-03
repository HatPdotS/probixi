from __future__ import annotations

from torch import Tensor

from . import Out, Params


def pair_cc(
    offsets: Tensor,
    keys_a: Tensor,
    vals_a: Tensor,
    groups_a: Tensor,
    keys_b: Tensor,
    vals_b: Tensor,
    partners: Tensor,
    params: Params,
) -> Out:
    from ...ambigator import _pair_cc_reference

    return Out(*_pair_cc_reference(offsets, keys_a, vals_a, groups_a, keys_b, vals_b, partners, params.n_groups))
