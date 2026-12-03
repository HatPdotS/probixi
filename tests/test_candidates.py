"""The candidate stage: ranking, chunked first-match selection, cell_check and
refine_cells against the scalar functions they replace."""

from __future__ import annotations

import math

import pytest
import torch

from probixi import steps
from probixi.indexer.candidates import first_pass, pad_frames, rank, take
from probixi.indexer.lattice import B_to_cell, cell_to_B
from probixi.indexer.refine import _assign_hkls, _axis_angle_to_rotation, refine_cell
from probixi.io.cell import CellParams
from probixi.steps.cell_check import Params as CheckParams

CUDA = torch.cuda.is_available()
HEX = CellParams(62.0, 62.0, 111.0, math.pi / 2, math.pi / 2, 2 * math.pi / 3, lattice_type="hexagonal")
MONO = CellParams(40.0, 75.0, 90.0, math.pi / 2, 1.8, math.pi / 2, lattice_type="monoclinic", unique_axis="b")


def test_rank_orders_by_score_and_puts_eligible_first():
    soft = torch.tensor([[3.0, 9.0, 5.0, 7.0], [1.0, 2.0, 0.0, 0.0]])
    rmsd = torch.full_like(soft, 0.01)
    n = torch.tensor([[10, 3, 10, 10], [10, 10, 0, 0]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    r = rank(soft, rmsd, n, valid, min_indexed=6)
    # frame 0: by score 1, 3, 2, 0; candidate 1 has 3 peaks, so it goes last
    assert r.order[0].tolist() == [3, 2, 0, 1]
    assert r.order[1, :2].tolist() == [1, 0]
    assert r.n_eligible.tolist() == [3, 2]
    index, real = take(r, 2, 2)
    assert index[0].tolist() == [0, 1] and real[0].tolist() == [True, False]
    assert real[1].tolist() == [False, False]


def test_rmsd_breaks_ties_only():
    soft = torch.tensor([[5.0, 5.0, 4.9]])
    rmsd = torch.tensor([[0.02, 0.01, 0.0]])
    r = rank(soft, rmsd, torch.full((1, 3), 10), torch.ones(1, 3, dtype=torch.bool), 6)
    assert r.order[0].tolist() == [1, 0, 2]


def test_first_pass_takes_the_first_true_column():
    passed = torch.tensor([[False, True, True], [False, False, False], [True, False, True]])
    col, hit = first_pass(passed)
    assert col[[0, 2]].tolist() == [1, 0] and hit.tolist() == [True, False, True]


def test_pad_frames():
    out, valid = pad_frames([torch.ones(2), torch.ones(3) * 2])
    assert out.tolist() == [[1, 1, 0], [2, 2, 2]] and valid.sum().item() == 5


def _rotations(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [_axis_angle_to_rotation(torch.randn(3, generator=g)) for _ in range(n)]


@pytest.mark.parametrize("cell", [HEX, MONO])
def test_cell_check_matches_the_scalar_functions(cell):
    A = torch.stack([U @ cell_to_B(cell) for U in _rotations(6)] + [torch.zeros(3, 3)])
    target = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    out = steps.get("cell_check")(A, CheckParams(target, 0.05, math.radians(3.0)))
    for i in range(len(A)):
        try:
            ref = B_to_cell(A[i])
        except Exception:
            assert not out.valid[i]
            continue
        values = torch.tensor([ref.a, ref.b, ref.c, ref.alpha, ref.beta, ref.gamma], dtype=torch.float64)
        assert out.valid[i] and out.match[i]
        torch.testing.assert_close(out.cell[i], values, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out.B[i], cell_to_B(ref, dtype=A.dtype), rtol=1e-5, atol=1e-7)
    other = steps.get("cell_check")(A[:1] * 1.2, CheckParams(target, 0.05, math.radians(3.0)))
    assert other.valid[0] and not other.match[0]


def _crystal(cell, scale=1.01, seed=0, n=300, noise=2e-4):
    # a target cell, observed peaks of a cell 1 % larger, and its hkl assignment
    g = torch.Generator().manual_seed(seed)
    U = _rotations(1, seed)[0].double()
    truth = CellParams(cell.a * scale, cell.b * scale, cell.c * scale, cell.alpha, cell.beta, cell.gamma)
    hkl = torch.randint(-8, 9, (n, 3), generator=g).double()
    hkl = hkl[hkl.abs().sum(-1) > 0]
    q = hkl @ (U @ cell_to_B(truth, dtype=torch.float64)).T + noise * torch.randn(len(hkl), 3, generator=g, dtype=torch.float64)
    A0 = U @ cell_to_B(cell, dtype=torch.float64)
    h, sel = _assign_hkls(A0, q, 0.02)
    return A0, q, h, sel, truth


@pytest.mark.parametrize("cell", [HEX, MONO])
def test_refine_cell_recovers_the_cell(cell):
    A0, q, h, sel, truth = _crystal(cell)
    out = refine_cell(A0, q, h, sel, cell, 0.02)
    assert out is not None and out[4]
    rec = B_to_cell(out[0])
    assert rec.a == pytest.approx(truth.a, rel=2e-3)
    assert rec.c == pytest.approx(truth.c, rel=2e-3)


def _builder(cell, R):
    # a bare Indexer with what _build_indexing_results reads
    from probixi.indexer.indexer import CellMatchConfig, Indexer, RefineConfig, SeedConfig
    from probixi.steps.refine_cells import dofs_of

    ix = object.__new__(Indexer)
    ix.seed, ix.refine, ix.cell_match = SeedConfig(), RefineConfig(cell_batch=R), CellMatchConfig()
    ix.target_cell = cell
    ix.q_tolerance = 0.02
    ix._cell_dofs = dofs_of(cell)
    ix._geometry_at = lambda i: {"wavelength": 1.0}
    ix._adu_per_photon = lambda: 1.0
    ix.lift = None
    return ix


@pytest.mark.parametrize("R", [1, 2, 3, 8])
def test_the_chunk_size_does_not_change_the_choice(R):
    # frames whose candidates are a mix of wrong cells and right ones at different ranks
    from probixi.indexer.refine import RefineResult

    frames = []
    for f in range(5):
        A0, q, h, sel, _ = _crystal(MONO, seed=f, noise=1e-4)
        wrong = [A0 * s for s in (1.3, 0.7, 1.15)]
        right_at = f % 4  # the right cell sits at rank 0, 1, 2, 3
        cands = wrong[:right_at] + [A0] + wrong[right_at:]
        A = torch.stack(cands).float()
        hkl = torch.stack([_assign_hkls(a.double(), q, 0.02)[0] for a in A]).long()
        idx = torch.stack([_assign_hkls(a.double(), q, 0.02)[1] for a in A])
        K = len(cands)
        soft = torch.arange(K, 0, -1).float()  # rank = candidate order
        rr = RefineResult(A, torch.full((K,), 0.01), idx.sum(-1), soft, idx, hkl, torch.zeros(1))
        frames.append(dict(result=rr, frame_index=f, n_peaks=len(q), positions=torch.zeros(len(q), 2),
                           q=q.float(), intensities=None, sigmas=None))
    reference = _builder(MONO, 1)._build_indexing_results([dict(d) for d in frames])
    out = _builder(MONO, R)._build_indexing_results([dict(d) for d in frames])
    assert all(r is not None for r in reference)
    for a, b in zip(reference, out):
        assert torch.equal(a.A, b.A) and a.n_indexed == b.n_indexed and a.cell == b.cell


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("cell", [HEX, MONO])
def test_refine_cells_kernel_matches_the_reference(cell):
    from probixi.steps import Ragged
    from probixi.steps._capture import compare
    from probixi.steps.refine_cells import Params, dofs_of

    crystals = [_crystal(cell, seed=s) for s in range(12)]
    A = torch.stack([c[0] for c in crystals]).cuda()
    sizes = [len(c[1]) for c in crystals]
    q = Ragged.from_sizes(torch.cat([c[1] for c in crystals]).cuda(), sizes)
    h = Ragged.from_sizes(torch.cat([c[2] for c in crystals]).long().cuda(), sizes)
    s = Ragged.from_sizes(torch.cat([c[3] for c in crystals]).cuda(), sizes)
    wl = torch.full((len(crystals),), 1.0, dtype=torch.float64, device="cuda")
    p = Params(dofs_of(cell), 0.02)
    step = steps.get("refine_cells")
    res = compare(step.run("reference", A, q, h, s, wl, p), step.run("triton", A, q, h, s, wl, p), step.compare)
    for field in ("A", "rmsd", "hkl", "indexed", "improved", "dead"):
        assert res[field]["failed"] == 0, (field, res[field])
