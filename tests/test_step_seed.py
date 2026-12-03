"""seed (sphere_seed_candidates for a batch of frames) and disk_overlap_counts
over several frames at once, against the per-frame functions."""

from __future__ import annotations

import math

import pytest
import torch

from probixi.indexer.integrate import disk_overlap_counts
from probixi.indexer.lattice import cell_to_B
from probixi.indexer.seed import _induced_inlier_counts, sphere_seed_candidates
from probixi.io import CellParams
from probixi.steps import Ragged
from probixi.steps.seed import STEP, Params, count


def _frames(seed, sizes, B):
    g = torch.Generator().manual_seed(seed)
    qs, ws = [], []
    for n in sizes:
        U = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
        hkl = torch.randint(-6, 7, (n, 3), generator=g).float()
        qs.append(hkl @ (U @ B).T + torch.randn(n, 3, generator=g) * 0.002)
        ws.append(torch.rand(n, generator=g))
    return qs, ws


@pytest.mark.parametrize("weighted", [True, False])
def test_seed_gives_each_frame_its_own_candidates(weighted):
    cell = CellParams(a=62.0, b=62.0, c=110.0, alpha=math.pi / 2, beta=math.pi / 2, gamma=2 * math.pi / 3)
    B = cell_to_B(cell)
    qs, ws = _frames(0, (40, 7, 80, 1, 25, 0, 3), B)
    p = Params(0.02, 600, 30, 8, 16)
    w = Ragged.from_list(ws, like=ws[0][:0]) if weighted else None
    out = STEP.run("reference", Ragged.from_list(qs, like=qs[0][:0]), w, B, p)
    for f, (q, wf) in enumerate(zip(qs, ws)):
        wf = wf if weighted else None
        ref = sphere_seed_candidates(q, B, 0.02, 600, 30, 8, 16, weights=wf)
        k = count(p, len(q))
        assert k == len(ref)
        if not k:
            continue
        got = out.A[f, :k]
        # the same candidates with the same induced inlier weight (ties may reorder)
        sr = _induced_inlier_counts(ref, q, 0.02, weights=wf).sort().values
        sg = _induced_inlier_counts(got, q, 0.02, weights=wf).sort().values
        assert torch.allclose(sr.float(), sg.float())
        assert sum(any(torch.allclose(a, b, atol=1e-6) for b in ref) for a in got) == k


def test_disk_overlaps_over_frames_equal_one_call_per_frame():
    g = torch.Generator().manual_seed(1)
    frames = [torch.rand(n, 2, generator=g) * 60 for n in (300, 0, 700, 40, 1)]
    radii = [torch.full((len(p),), 3.0) + torch.rand(len(p), generator=g) for p in frames]
    panels = [(p[:, 0] > 30).long() + 1 for p in frames]
    alone = [disk_overlap_counts(p, r, pn) if len(p) else torch.zeros(0, dtype=torch.long) for p, r, pn in zip(frames, radii, panels)]
    together = disk_overlap_counts(torch.cat(frames), torch.cat(radii), torch.cat(panels), [len(p) for p in frames])
    assert torch.equal(together, torch.cat(alone))
    with pytest.raises(ValueError):
        disk_overlap_counts(torch.cat(frames), torch.cat(radii), torch.cat(panels), [1, 2])
