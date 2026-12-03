"""refine_cells: the Triton and Rust kernels against the torch reference
(docs/design/step-backends.md §9) on synthetic crystals, sizes far beyond any
old cap, and degenerate inputs (no peaks, no inliers, too few inliers, a
singular or non-finite start, no wavelength)."""

from __future__ import annotations

import math
import os

import pytest
import torch

from probixi import steps
from probixi.indexer.lattice import cell_to_B
from probixi.indexer.refine import _assign_hkls, _axis_angle_to_rotation
from probixi.io.cell import CellParams
from probixi.steps import Ragged
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.refine_cells import Params, dofs_of

CUDA = torch.cuda.is_available()
NO_RUST = has("refine_cells_f64")
F64 = torch.float64
Q_TOL = 0.02
FIELDS = ("A", "hkl", "indexed", "rmsd", "improved", "dead")

HEX = CellParams(62.0, 62.0, 111.0, math.pi / 2, math.pi / 2, 2 * math.pi / 3, lattice_type="hexagonal")
MONO = CellParams(40.0, 75.0, 90.0, math.pi / 2, 1.8, math.pi / 2, lattice_type="monoclinic", unique_axis="b")
TRI = CellParams(35.0, 48.0, 61.0, 1.45, 1.75, 1.62)  # triclinic: all six free
CUBIC = CellParams(52.0, 52.0, 52.0, math.pi / 2, math.pi / 2, math.pi / 2, lattice_type="cubic")
CELLS = dict(hex=HEX, mono=MONO, tri=TRI, cubic=CUBIC)


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def _crystal(cell, seed, n, scale=1.01, start=1.0, noise=2e-4):
    # peaks of a cell `scale` times the target, the target cell (times `start`)
    # as the starting A, and that start's hkl assignment
    g = torch.Generator().manual_seed(seed)
    U = _axis_angle_to_rotation(torch.randn(3, generator=g, dtype=F64))
    truth = CellParams(cell.a * scale, cell.b * scale, cell.c * scale, cell.alpha, cell.beta, cell.gamma)
    hkl = torch.randint(-8, 9, (n, 3), generator=g).to(F64)
    q = hkl @ (U @ cell_to_B(truth, dtype=F64)).T + noise * torch.randn(n, 3, generator=g, dtype=F64)
    A0 = U @ cell_to_B(cell, dtype=F64) * start
    h, sel = _assign_hkls(A0, q, Q_TOL)
    return A0, q, h.long(), sel


def _args(crystals, wavelengths, device="cpu", a_dtype=torch.float32, q_dtype=torch.float32):
    sizes = [len(c[1]) for c in crystals]
    A = torch.stack([c[0] for c in crystals]) if crystals else torch.zeros(0, 3, 3, dtype=F64)
    q = torch.cat([c[1] for c in crystals]) if crystals else torch.zeros(0, 3, dtype=F64)
    h = torch.cat([c[2] for c in crystals]) if crystals else torch.zeros(0, 3, dtype=torch.long)
    s = torch.cat([c[3] for c in crystals]) if crystals else torch.zeros(0, dtype=torch.bool)
    return (
        A.to(device, a_dtype),
        Ragged.from_sizes(q.to(device, q_dtype), sizes),
        Ragged.from_sizes(h.to(device), sizes),
        Ragged.from_sizes(s.to(device), sizes),
        torch.tensor(wavelengths, dtype=F64).to(device),
    )


def _mixed(cell):
    # right and slightly wrong starts, a wrong cell, few to many peaks, with and without a wavelength
    cs, wl = [], []
    for i, (n, scale, start) in enumerate(
        [(9, 1.01, 1.0), (14, 1.0, 1.0), (40, 1.02, 0.99), (150, 0.99, 1.0), (400, 1.01, 1.01),
         (60, 1.0, 1.3), (250, 1.03, 1.0), (33, 1.01, 0.98), (120, 1.0, 1.0), (300, 0.98, 1.0)]
    ):
        cs.append(_crystal(cell, seed=i, n=n, scale=scale, start=start))
        wl.append(0.0 if i % 4 == 3 else 1.0 + 0.1 * i)
    return cs, wl


def _degenerate(cell):
    good = _crystal(cell, seed=20, n=80)
    no_peaks = (good[0], good[1][:0], good[2][:0], good[3][:0])
    no_inliers = (good[0], good[1], good[2], torch.zeros_like(good[3]))
    few = good[3].clone()
    few[2:] = False  # two inliers: fewer than a third of the parameters' count
    too_few = (good[0], good[1], good[2], few)
    zero_A = (torch.zeros(3, 3, dtype=F64), good[1], good[2], good[3])
    nan_A = (torch.full((3, 3), float("nan"), dtype=F64), good[1], good[2], good[3])
    q_nan = good[1].clone()
    q_nan[5] = float("nan")
    bad_peak = (good[0], q_nan, good[2], good[3])
    cs = [no_peaks, no_inliers, too_few, zero_A, nan_A, bad_peak, good, good]
    return cs, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]


def _case(name, device):
    """(args, params) of a named case on `device`."""
    cell = MONO
    params = Params(dofs_of(cell), Q_TOL)
    kind, _, which = name.partition(":")
    if kind == "mixed":
        cell = CELLS[which]
        return _args(*_mixed(cell), device), Params(dofs_of(cell), Q_TOL)
    if kind == "mixed64":  # float64 A and q
        cell = CELLS[which]
        return _args(*_mixed(cell), device, F64, F64), Params(dofs_of(cell), Q_TOL)
    if kind == "empty":
        return _args([], [], device), params
    if kind == "one":
        return _args([_crystal(cell, seed=3, n=50)], [1.03], device), params
    if kind == "degenerate":
        return _args(*_degenerate(cell), device), params
    if kind == "large":  # one crystal far beyond every old cap (128, 1024, 8192 peaks)
        cs = [_crystal(cell, seed=4, n=7), _crystal(cell, seed=5, n=30000, scale=1.02), _crystal(cell, seed=6, n=11)]
        return _args(cs, [1.0, 1.0, 0.0], device), params
    if kind == "many":  # many crystals of a frame-like size
        g = torch.Generator().manual_seed(7)
        sizes = torch.randint(0, 60, (1500,), generator=g).tolist()
        cs = [_crystal(cell, seed=100 + i, n=n, scale=1.0 + 0.01 * (i % 3)) for i, n in enumerate(sizes)]
        return _args(cs, [1.0] * len(cs), device), params
    if kind == "params":  # no rounds, one step per round, more of both
        # (no steps at all, iters 0, leaves A = A0 up to rounding: `improved` is then
        # a tie, after == before, which the exact rule cannot judge)
        rounds, iters = {"r0": (0, 8), "i1": (2, 1), "r3i12": (3, 12)}[which]
        cs, wl = _mixed(MONO)
        return _args(cs, wl, device), params._replace(rounds=rounds, iters=iters)
    raise KeyError(name)


CASES = [
    *(f"mixed:{c}" for c in CELLS),
    "mixed64:tri",
    "empty",
    "one",
    "degenerate",
    "large",
    "many",
    "params:r0",
    "params:i1",
    "params:r3i12",
]


def _check(kind, device, name):
    step = steps.get("refine_cells")
    args, params = _case(name, device)
    ref = step.run("reference", *args, params)
    out = step.run(kind, *args, params)
    res = compare(ref, out, step.compare)
    worst = {f: res[f].get("max_of_tol") for f in ("A", "rmsd")}
    print(f"refine_cells {kind} {name}: max error / tolerance {worst}")
    for field in FIELDS:
        assert res[field]["failed"] == 0, (field, res[field])
    assert out.A.dtype == F64 and out.rmsd.dtype == F64 and out.hkl.values.dtype == torch.int64
    assert out.improved.dtype == torch.bool and out.dead.dtype == torch.bool and out.indexed.values.dtype == torch.bool
    return ref, out


def test_reference_on_edge_cases():
    # what the degenerate crystals give, whichever backend runs
    step = steps.get("refine_cells")
    ref = step.run("reference", *_case("degenerate", "cpu")[0], _case("degenerate", "cpu")[1])
    # a NaN peak poisons the crystal's normal equations: no step is taken, the
    # crystal is not dead but its rmsd is NaN and it does not count as improved
    assert ref.dead.tolist() == [True, True, True, True, True, False, False, False]
    assert ref.improved.tolist() == [False] * 6 + [True, True]
    assert ref.rmsd[5].isnan()
    assert torch.isfinite(ref.A[6:]).all() and (ref.rmsd[6:] < 1e-3).all()
    empty = step.run("reference", *_case("empty", "cpu")[0], _case("empty", "cpu")[1])
    assert empty.A.shape == (0, 3, 3) and empty.hkl.values.shape == (0, 3) and empty.dead.shape == (0,)


def test_reference_recovers_a_large_crystal():
    step = steps.get("refine_cells")
    args, params = _case("large", "cpu")
    out = step.run("reference", *args, params)
    assert not out.dead.any() and out.improved.all()
    assert out.indexed.runs()[1].float().mean() > 0.99


@pytest.mark.skipif(NO_RUST is not None, reason=str(NO_RUST))
@pytest.mark.parametrize("name", CASES)
def test_rust_matches_the_reference(name):
    _check("rust", "cpu", name)


@pytest.mark.skipif(NO_RUST is not None, reason=str(NO_RUST))
def test_rust_threads_do_not_change_the_result(monkeypatch):
    step = steps.get("refine_cells")
    args, params = _case("mixed:mono", "cpu")
    monkeypatch.setenv("PROBIXI_NATIVE_THREADS", "1")
    one = step.run("rust", *args, params)
    monkeypatch.setenv("PROBIXI_NATIVE_THREADS", str(max(2, os.cpu_count() or 2)))
    many = step.run("rust", *args, params)
    for a, b in zip(one, many):
        a, b = (a.values, b.values) if isinstance(a, Ragged) else (a, b)
        assert torch.equal(a, b)


@pytest.mark.skipif(NO_RUST is not None, reason=str(NO_RUST))
def test_the_step_runs_rust_on_the_cpu():
    from probixi._env import Env, use_env

    args, params = _case("one", "cpu")
    with use_env(Env()):
        steps.get("refine_cells")(*args, params)
    assert "refine_cells/rust" in steps.counters()["calls"]
    assert not steps.counters()["fallbacks"]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", CASES)
def test_triton_matches_the_reference(name):
    _check("triton", "cuda", name)
