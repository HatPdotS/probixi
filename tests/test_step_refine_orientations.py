"""refine_orientations: the torch reference, the Triton kernel (CUDA) and the Rust
kernel (CPU) on synthetic frames, including sizes far beyond the old 128-peak cap.

Kernels are compared with the reference by the step's own rules (Close: rtol 1e-4,
atol 1e-4 x the field's RMS; Exact for hkl, inliers and counts). The synthetic
candidates lie near the true orientation, so every candidate is well determined;
each comparison prints its largest error as a fraction of the tolerance.
"""

from __future__ import annotations

import math

import pytest
import torch

from probixi import steps
from probixi.indexer.lattice import cell_to_B
from probixi.indexer.refine import refine_multiframe_known_B
from probixi.io import CellParams
from probixi.steps import FallbackWarning, Ragged
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.refine_orientations import STEP, Params, pack, unpack

CUDA = torch.cuda.is_available()
RUST = has("refine_orientations_f32") is None
TOL = 2e-3


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def _rotation(g: torch.Generator, max_deg=None) -> torch.Tensor:
    # a random rotation (float64); with max_deg, by an angle of at most that
    axis = torch.randn(3, generator=g, dtype=torch.float64)
    axis = axis / axis.norm()
    angle = (
        float(torch.rand(1, generator=g, dtype=torch.float64)) * 2 * math.pi
        if max_deg is None
        else math.radians(max_deg) * float(torch.rand(1, generator=g, dtype=torch.float64))
    )
    K = torch.tensor(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=torch.float64
    )
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _frames(seed, sizes, dtype=torch.float32, weights=True, spread_deg=0.3, outliers=0.2):
    # per frame (K, N): K candidates within spread_deg of the true orientation, and
    # N peaks, a fifth of them off the lattice; lists, on the CPU
    g = torch.Generator().manual_seed(seed)
    cell = CellParams(a=61.0, b=73.0, c=89.0, alpha=math.pi / 2, beta=math.radians(97.0), gamma=math.pi / 2)
    B = cell_to_B(cell, dtype=torch.float64)
    A, q, w = [], [], []
    for K, N in sizes:
        A_true = _rotation(g) @ B
        n_out = int(N * outliers) if N >= 5 else 0
        hkl = torch.randint(-8, 9, (N - n_out, 3), generator=g).to(torch.float64)
        hkl[(hkl == 0).all(-1)] = 1.0
        q_in = hkl @ A_true.T + torch.randn(N - n_out, 3, generator=g, dtype=torch.float64) * TOL / 10
        q_out = (torch.rand(n_out, 3, generator=g, dtype=torch.float64) - 0.5) * 0.3
        qs = torch.cat([q_in, q_out])[torch.randperm(N, generator=g)]
        A.append(torch.stack([_rotation(g, spread_deg) @ A_true for _ in range(K)] or [B[:0]]).reshape(K, 3, 3).to(dtype))
        q.append(qs.to(dtype))
        w.append((0.2 + 0.8 * torch.rand(N, generator=g, dtype=torch.float64)).to(dtype))
    return A, q, (w if weights else None)


# the cases every backend is checked on: (name, per-frame (K, N), Params, weights)
CASES = {
    "small": ([(8, 40), (5, 60), (12, 25)], Params(TOL, 1e-3, 120, 10, 6), True),
    "beyond the old cap": ([(200, 1500), (3, 40), (140, 300)], Params(TOL, 1e-3, 60, 10, 6), True),
    "empty frames": ([(0, 30), (6, 0), (4, 50), (0, 0)], Params(TOL, 1e-3, 40, 10, 6), True),
    "one item": ([(1, 1)], Params(TOL, 1e-3, 30, 10, 6), True),
    "few peaks": ([(4, 3), (3, 7), (2, 2)], Params(TOL, 1e-3, 50, 7, 6), False),
    "no weights": ([(10, 80), (7, 33)], Params(TOL, 1e-3, 80, 10, 6), False),
    "no steps": ([(6, 40), (3, 20)], Params(TOL, 1e-3, 0, 10, 6), True),
    "never reassigned": ([(6, 40), (3, 20)], Params(TOL, 1e-3, 50, 0, 6), True),
}


def _args(case, device, dtype=torch.float32, seed=0):
    sizes, params, weights = CASES[case]
    A, q, w = _frames(seed, sizes, dtype=dtype, weights=weights)
    A = [a.to(device) for a in A]
    q = [x.to(device) for x in q]
    w = None if w is None else [x.to(device) for x in w]
    return (*pack(A, q, w), params)


def _check(case, ref, out):
    res = compare(ref, out, STEP.compare)
    worst = {k: round(v.get("max_of_tol", float(v["failed"])), 4) for k, v in res.items()}
    print(f"refine_orientations {case}: max error / tolerance {worst}")
    assert all(v["failed"] == 0 for v in res.values()), res
    for f in ("A", "rmsd", "n_indexed", "soft_score", "indexed", "hkl"):
        a, b = getattr(ref, f), getattr(out, f)
        assert a.sizes == b.sizes and torch.equal(a.offsets.cpu(), b.offsets.cpu()), f
        assert a.values.dtype == b.values.dtype and a.values.device == b.values.device, f
    assert ref.history.shape == out.history.shape and ref.history.device == out.history.device


# -- the reference ----------------------------------------------------------------------


def test_reference_refines_toward_the_true_orientation():
    A, q, w = _frames(1, [(6, 80), (4, 50)], spread_deg=0.4)
    args = pack(A, q, w)
    out = STEP.run("reference", *args, Params(TOL, 1e-3, 150, 10, 6))
    before = STEP.run("reference", *args, Params(TOL, 1e-3, 0, 10, 6))
    # every candidate finds the frame's lattice: most peaks indexed, residual small
    assert (out.n_indexed.values >= before.n_indexed.values).all()
    assert (out.rmsd.values < TOL / 3).all()
    for run, n in zip(out.n_indexed.runs(), q):
        assert (run >= int(0.7 * len(n))).all()
    # the loss history: per frame, summed over its candidates, falling
    assert out.history.shape == (2, 150)
    assert (out.history[:, -1] < out.history[:, 0]).all()


def test_reference_layout_and_edge_cases():
    out = STEP.run("reference", *_args("empty frames", "cpu"))
    assert out.A.sizes == (0, 6, 4, 0)
    assert out.indexed.sizes == (0, 0, 200, 0) and out.hkl.values.shape == (200, 3)
    assert out.history.shape == (4, 40)
    # a frame without peaks keeps its candidates, with nothing indexed and the
    # degenerate loss of 1 per candidate
    assert torch.equal(out.A.runs()[1], _args("empty frames", "cpu")[0].runs()[1])
    assert (out.n_indexed.runs()[1] == 0).all() and (out.rmsd.runs()[1] == 0).all()
    assert torch.allclose(out.history[1], torch.full((40,), 6.0))
    assert (out.history[0] == 0).all() and (out.history[3] == 0).all()
    # no frames at all
    empty = STEP.run("reference", *pack([], [], None), Params())
    assert len(empty.A) == 0 and empty.history.shape == (0, 200)
    # float64 in, float64 out
    out64 = STEP.run("reference", *_args("small", "cpu", torch.float64))
    assert out64.A.values.dtype == torch.float64 and out64.history.dtype == torch.float64


def test_facade_gives_one_result_per_frame_with_a_frame_of_no_weights():
    A, q, w = _frames(2, [(5, 30), (3, 20)])
    w[1] = None
    with steps.use_backends("reference"):
        res = refine_multiframe_known_B(A, q, q_tolerance=TOL, max_iters=30, weights_per_frame=w)
    out = STEP.run("reference", *pack(A, q, [w[0], torch.ones(20)]), Params(TOL, 1e-3, 30, 10, 6))
    assert [r.A.shape for r in res] == [(5, 3, 3), (3, 3, 3)]
    assert [r.hkl.shape for r in res] == [(5, 30, 3), (3, 20, 3)]
    assert [r.indexed.shape for r in res] == [(5, 30), (3, 20)]
    assert [r.history.shape for r in res] == [(30,), (30,)]
    for r, o in zip(res, unpack(out, [30, 20])):
        for f in ("A", "rmsd", "n_indexed", "soft_score", "indexed", "hkl", "history"):
            assert torch.equal(getattr(r, f), getattr(o, f)), f


def test_step_splits_and_merges_frames_by_item():
    # per-item admission: a kernel taking some frames and the reference the rest gives
    # the reference's result on every frame
    from probixi.steps._dispatch import _merge

    args = _args("small", "cpu")
    ref = STEP.run("reference", *args)
    parts = [(idx, STEP.run("reference", *STEP._split(args, {}, idx)[0])) for idx in ([0, 2], [1])]
    merged = _merge(parts, 3)
    res = compare(ref, merged, STEP.compare)
    assert all(v["failed"] == 0 for v in res.values()), res


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_reference_on_mps_matches_the_cpu():
    from probixi.steps._dispatch import _to

    for case in ("small", "empty frames"):
        out = STEP.run("reference", *_args(case, "mps"))
        _check(case + " (reference on mps)", STEP.run("reference", *_args(case, "cpu")), _to(out, "cpu"))


# -- Triton ---------------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("case", sorted(CASES))
def test_triton_matches_the_reference(case):
    args = _args(case, "cuda")
    _check(case + " (triton)", STEP.run("reference", *args), STEP.run("triton", *args))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_and_the_reference_do_not_sync():
    args = _args("beyond the old cap", "cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        STEP.run("triton", *args)
        STEP.run("reference", *args)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_dispatch_takes_every_size_on_triton():
    import warnings

    from probixi.steps import use_backends

    A, q, w = _frames(3, [(3, 40), (130, 129), (2, 700)])
    A, q, w = [a.cuda() for a in A], [x.cuda() for x in q], [x.cuda() for x in w]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        with use_backends(fallback="error"):
            res = refine_multiframe_known_B(A, q, q_tolerance=TOL, max_iters=20, weights_per_frame=w)
    assert [r.hkl.shape for r in res] == [(3, 40, 3), (130, 129, 3), (2, 700, 3)]
    c = steps.counters()
    assert c["calls"]["refine_orientations/triton"]["items"] == 3 and not c["fallbacks"]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_refuses_only_dtype_and_gradients():
    from probixi.steps.refine_orientations import triton

    args = _args("small", "cuda")
    assert triton.accepts(*args).mask is None
    args64 = _args("small", "cuda", torch.float64)
    assert triton.accepts(*args64).mask is False
    A = args[0]
    grad = Ragged(A.values.clone().requires_grad_(), A.offsets, A.sizes)
    assert triton.accepts(grad, *args[1:]).mask is False


# -- Rust -----------------------------------------------------------------------------------


@pytest.mark.skipif(not RUST, reason="probixi_native has no refine_orientations")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", sorted(CASES))
def test_rust_matches_the_reference(case, dtype):
    args = _args(case, "cpu", dtype)
    _check(f"{case} (rust, {dtype})", STEP.run("reference", *args), STEP.run("rust", *args))


@pytest.mark.skipif(not RUST, reason="probixi_native has no refine_orientations")
def test_dispatch_takes_every_size_on_rust():
    import warnings

    from probixi.steps import use_backends

    A, q, w = _frames(4, [(3, 40), (130, 129)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        with use_backends(fallback="error"):
            res = refine_multiframe_known_B(A, q, q_tolerance=TOL, max_iters=20, weights_per_frame=w)
    assert [r.hkl.shape for r in res] == [(3, 40, 3), (130, 129, 3)]
    assert steps.counters()["calls"]["refine_orientations/rust"]["items"] == 2


@pytest.mark.skipif(not RUST, reason="probixi_native has no refine_orientations")
def test_rust_refuses_only_dtype_and_gradients():
    from probixi.steps.refine_orientations import rust

    args = _args("small", "cpu")
    assert rust.accepts(*args).mask is None
    A = args[0]
    half = Ragged(A.values.half(), A.offsets, A.sizes)
    assert rust.accepts(half, *args[1:]).mask is False
    grad = Ragged(A.values.clone().requires_grad_(), A.offsets, A.sizes)
    assert rust.accepts(grad, *args[1:]).mask is False


# -- the replay rule: eligible candidates only ---------------------------------


def _ineligible_case():
    # frames whose candidates have from 0 to many inliers: a few peaks, some
    # candidates far from the true orientation
    A, q, w = _frames(3, [(6, 12), (5, 4), (4, 30)], spread_deg=0.3)
    g = torch.Generator().manual_seed(9)
    A = [torch.cat([a[:2], torch.stack([_rotation(g).to(a) @ x for x in a[2:]])]) if len(a) else a for a in A]
    params = Params(TOL, 1e-3, 40, 10, 6)
    args = (*pack(A, q, w), params)
    return args, STEP.run("reference", *args)


def _perturb(out, which, field="A"):
    # out with the values of the candidates `which` changed in `field`
    import copy

    o = copy.deepcopy(out)
    v = getattr(o, field).values
    v[which] = v[which] + (1.0 if v.is_floating_point() else 1)
    return o


def test_eligible_compares_only_candidates_ranking_can_pick():
    from probixi.steps._capture import compare_step

    args, ref = _ineligible_case()
    m = args[-1].min_indexed
    n = ref.n_indexed.values
    eligible, ineligible = torch.nonzero(n >= m).flatten(), torch.nonzero(n < m).flatten()
    assert len(eligible) and len(ineligible), n

    res = compare_step(STEP, ref, ref, args)
    assert res["_compared"] == dict(rule="subset", n=n.numel(), compared=len(eligible), failed=0)
    assert all(v["failed"] == 0 for v in res.values())
    # an ineligible candidate's solution is not compared, an eligible one's is
    for field in ("A", "rmsd", "soft_score"):
        assert all(v["failed"] == 0 for v in compare_step(STEP, ref, _perturb(ref, ineligible, field), args).values())
        assert compare_step(STEP, ref, _perturb(ref, eligible[:1], field), args)[field]["failed"] > 0
    # each eligible candidate's run of hkl is kept, the others' dropped
    peaks = [len(x) for x in args[1].runs()]
    assert res["hkl"]["n"] == 3 * sum(p * int((c >= m).sum()) for p, c in zip(peaks, ref.n_indexed.runs()))


def test_eligible_compares_a_candidate_eligible_in_either_output():
    # crossing min_indexed in one output only is a difference that matters
    from probixi.steps._capture import compare_step

    args, ref = _ineligible_case()
    m = args[-1].min_indexed
    n = ref.n_indexed.values
    i = int(torch.nonzero(n < m).flatten()[0])
    out = _perturb(ref, [i], "n_indexed")
    out.n_indexed.values[i] = m
    res = compare_step(STEP, ref, out, args)
    assert res["_compared"]["compared"] == int((n >= m).sum()) + 1
    assert res["n_indexed"]["failed"] == 1


def test_eligible_takes_the_facade_form():
    # the recorded calls hold lists of RefineResult (the facade's form)
    from probixi.steps._capture import compare_step

    args, ref = _ineligible_case()
    m = args[-1].min_indexed
    n_peaks = [len(x) for x in args[1].runs()]
    r = unpack(ref, n_peaks)
    bad = _perturb(ref, torch.nonzero(ref.n_indexed.values < m).flatten(), "A")
    res = compare_step(STEP, r, unpack(bad, n_peaks), args)
    assert res["_compared"]["compared"] == int((ref.n_indexed.values >= m).sum())
    assert all(v["failed"] == 0 for v in res.values()), res
    worse = _perturb(ref, torch.nonzero(ref.n_indexed.values >= m).flatten()[:1], "A")
    assert compare_step(STEP, r, unpack(worse, n_peaks), args)["A"]["failed"] > 0
