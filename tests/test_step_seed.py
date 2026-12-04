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


def test_disk_overlaps_match_a_brute_force_count():
    # a disk pixel is shared when another disk on the same panel covers it
    g = torch.Generator().manual_seed(5)
    pos = torch.rand(120, 2, generator=g) * 40 - 3
    rad = 1.5 + torch.rand(120, generator=g) * 3
    pan = (torch.rand(120, generator=g) * 2).long()
    got = disk_overlap_counts(pos, rad, pan)
    c = pos.round().long()
    want = []
    for i in range(120):
        e = int(rad[i].ceil())
        n = 0
        for dr in range(-e, e + 1):
            for dc in range(-e, e + 1):
                if dr * dr + dc * dc > rad[i] ** 2:
                    continue
                r, cc = c[i, 0] + dr, c[i, 1] + dc
                others = (pan == pan[i]) & ((r - c[:, 0]) ** 2 + (cc - c[:, 1]) ** 2 <= rad**2)
                others[i] = False
                n += bool(others.any())
        want.append(n)
    assert got.tolist() == want


def test_mask_touch_counts_from_the_foreground_equal_the_full_scan():
    from probixi.peakfinding.peaks.blobs import mask_touch_counts, mask_touch_counts_at

    g = torch.Generator().manual_seed(6)
    H, W = 50, 70
    valid = torch.rand(H, W, generator=g) > 0.05
    valid[:, 0] = False
    labels = torch.zeros(H, W, dtype=torch.long)
    fg = torch.randperm(H * W, generator=g)[:600]
    labels.view(-1)[fg] = torch.randint(1, 40, (600,), generator=g)
    labels.view(-1)[fg[:5]] = 45  # labels beyond n_blobs are not counted
    assert torch.equal(mask_touch_counts_at(labels, 40, valid, fg), mask_touch_counts(labels, 40, valid))


CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("weighted", [True, False])
def test_triton_seed_equals_the_reference(weighted):
    # the kernels keep the reference's float32 products and sum in float64: the
    # inlier weights are equal, the fitness to its last bits, and so the
    # candidates are the same
    from probixi.steps.seed import reference, triton as tri

    cell = CellParams(a=62.0, b=62.0, c=110.0, alpha=math.pi / 2, beta=math.pi / 2, gamma=2 * math.pi / 3)
    B = cell_to_B(cell).cuda()
    for seed, sizes, p in [(0, (40, 7, 80, 1, 25, 0, 3), Params(0.02, 600, 30, 8, 16)),
                           (3, (80, 80, 12, 60), Params(0.0115, 6000, 120, 32, 64)),
                           (4, (20, 9, 29), Params(0.0115, 12000, 240, 64, 128))]:
        qs, ws = _frames(seed, sizes, B.cpu())
        q = Ragged.from_list([x.cuda() for x in qs], like=qs[0][:0].cuda())
        w = Ragged.from_list([x.cuda() for x in ws], like=ws[0][:0].cuda()) if weighted else None
        ref = STEP.run("reference", q, w, B, p)
        got = STEP.run("triton", q, w, B, p)
        assert torch.equal(ref.A, got.A), (seed, sizes)
    # the two passes themselves
    g = torch.Generator(device="cuda").manual_seed(7)
    F, N, D, C = 3, 50, 1000, 700
    qp = torch.randn(F, N, 3, device="cuda", generator=g) * 0.05
    wt = torch.rand(F, N, device="cuda", generator=g)
    sizes_t = torch.tensor([50, 31, 0], device="cuda")
    wt[1, 31:] = 0
    wt[2] = 0
    qp[1, 31:] = 0
    qp[2] = 0
    La = torch.randn(D, 3, device="cuda", generator=g) * 40
    total = wt.sum(1).clamp_min(1e-12)
    torch.testing.assert_close(tri.fitness(La, qp, wt, total, sizes_t), reference.fitness(La, qp, wt, total, sizes_t),
                               rtol=1e-12, atol=1e-12)
    A = torch.linalg.qr(torch.randn(F, C, 3, 3, device="cuda", generator=g))[0] * 0.02
    Ai = torch.linalg.inv_ex(A)[0]
    assert torch.equal(tri.scores(A, Ai, qp, wt, sizes_t, 0.005), reference.scores(A, Ai, qp, wt, sizes_t, 0.005))
