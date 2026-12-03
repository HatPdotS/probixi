"""pair_cc: the torch reference against a direct computation, and the Triton
(CUDA) and Rust (CPU) kernels against the reference, on synthetic crystals
built like Ambigator's inputs (there are no recorded calls: the step runs in
the post-run ambiguity resolution).

Measured errors are printed as fractions of the tolerance (run with ``-s``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from probixi import steps
from probixi.steps import use_backends
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.pair_cc import STEP, Out, Params

CUDA = torch.cuda.is_available()
RUST = has("pair_cc_f32") is None
KERNELS = [
    pytest.param("triton", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", marks=pytest.mark.skipif(not RUST, reason=str(has("pair_cc_f32")))),
]
DEVICE = {"triton": "cuda", "rust": "cpu", "reference": "cpu"}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


# -- inputs ----------------------------------------------------------------------------


def _crystals(
    n,
    n_partners,
    *,
    seed=0,
    sizes=(0, 400),
    n_slots=3000,
    n_groups=3,
    masked=0.0,
    key_dtype=torch.int32,
    key_base=0,
):
    """Crystals as Ambigator._load builds them: per crystal, the sorted ASU slots
    it saw, mean intensities and resolution groups ("plain"), the same with the
    slots moved by the ambiguity operator ("reindexed"), and the partners.
    Half the crystals are indexed in the other choice. Intensities are
    Wilson-like (exponential) times a per-crystal scale and 10 % noise."""
    g = torch.Generator().manual_seed(seed)
    truth = torch.empty(n_slots, dtype=torch.float64).exponential_(generator=g) * 200.0 + 5.0
    shell = torch.randint(0, n_groups, (n_slots,), generator=g)
    perm = torch.randperm(n_slots, generator=g)
    twin = torch.arange(n_slots)
    twin[perm[0::2][: n_slots // 2]], twin[perm[1::2][: n_slots // 2]] = perm[1::2][: n_slots // 2], perm[0::2][: n_slots // 2]

    plain, reindexed, lengths = [], [], []
    for _ in range(n):  # building test data, one crystal at a time
        m = int(torch.randint(sizes[0], sizes[1] + 1, (1,), generator=g))
        m = min(m, n_slots)
        slots = torch.randperm(n_slots, generator=g)[:m]
        seen = twin[slots] if bool(torch.rand(1, generator=g) < 0.5) else slots
        value = truth[slots] * (0.5 + torch.rand(1, generator=g, dtype=torch.float64)) * (
            1.0 + 0.1 * torch.randn(m, generator=g, dtype=torch.float64)
        )
        group = shell[slots].clone()
        group[torch.rand(m, generator=g) < masked] = -1
        for out, keys in ((plain, seen), (reindexed, twin[seen])):
            order = torch.argsort(keys)
            out.append((keys[order], value[order], group[order]))
        lengths.append(m)

    def pack(runs):
        k = torch.cat([r[0] for r in runs]) if runs else torch.zeros(0, dtype=torch.int64)
        v = torch.cat([r[1] for r in runs]) if runs else torch.zeros(0, dtype=torch.float64)
        gr = torch.cat([r[2] for r in runs]) if runs else torch.zeros(0, dtype=torch.int64)
        return (k + key_base).to(key_dtype), v.to(torch.float32), gr.to(torch.int32)

    offsets = torch.zeros(n + 1, dtype=torch.int32)
    offsets[1:] = torch.tensor(lengths, dtype=torch.int64).cumsum(0) if n else offsets[1:]
    if n > 1:
        partners = torch.randint(0, n - 1, (n, n_partners), generator=g)
        partners += partners >= torch.arange(n).unsqueeze(1)  # never itself, as in resolve
    else:
        partners = torch.zeros((n, n_partners), dtype=torch.int64)
    return offsets, pack(plain), pack(reindexed), partners.to(torch.int32)


def _calls(offsets, plain, reindexed, partners, n_groups=3):
    # the two calls of Ambigator.resolve: plain against plain, reindexed against plain
    p = Params(n_groups)
    return [
        (offsets, *plain, plain[0], plain[1], partners, p),
        (offsets, *reindexed, plain[0], plain[1], partners, p),
    ]


def _to(args, device):
    return tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in args)


def _direct(offsets, ka, va, ga, kb, vb, partners, params):
    # float64 Pearson per group, pair by pair, with numpy: the definition
    off, ka, va, ga, kb, vb, partners = (np.asarray(t.cpu()) for t in (offsets, ka, va, ga, kb, vb, partners))
    va, vb = va.astype(np.float64), vb.astype(np.float64)
    n, C = partners.shape
    G = params.n_groups
    cc = np.zeros((n, C))
    novl = np.zeros((n, C), dtype=np.int32)
    for i in range(n):
        a = slice(off[i], off[i + 1])
        for c in range(C):
            j = partners[i, c]
            b = slice(off[j], off[j + 1])
            at = np.searchsorted(kb[b], ka[a], side="left")
            hit = at < (off[j + 1] - off[j])
            hit[hit] &= kb[b][at[hit]] == ka[a][hit]
            x, y, grp = va[a][hit], vb[b][at[hit]], ga[a][hit]
            total, shared = 0.0, 0
            for gi in range(G):
                m = grp == gi
                shared += int(m.sum())
                if m.sum() >= 2 and np.ptp(x[m]) > 0 and np.ptp(y[m]) > 0:
                    total += np.corrcoef(x[m], y[m])[0, 1]
            cc[i, c] = total / G if G else 0.0
            novl[i, c] = shared
    return Out(torch.from_numpy(cc), torch.from_numpy(novl))


def _check(ref, out, label):
    res = compare(ref, out, STEP.compare)
    print(f"pair_cc {label}: cc max {res['cc'].get('max_of_tol', 0.0):.3g} of tol "
          f"(p99 {res['cc'].get('p99_of_tol', 0.0):.3g}, n {res['cc']['n']}), novl failed {res['novl']['failed']}")
    assert res["cc"]["failed"] == 0 and res["novl"]["failed"] == 0, res
    assert out.cc.dtype == ref.cc.dtype and out.novl.dtype == torch.int32
    return res


# -- the reference ---------------------------------------------------------------------------


def test_reference_matches_a_direct_computation():
    offsets, plain, reindexed, partners = _crystals(40, 12, seed=1, sizes=(0, 120), n_slots=400, masked=0.05)
    for args in _calls(offsets, plain, reindexed, partners):
        ref = STEP.run("reference", *args)
        want = _direct(*args)
        assert torch.equal(ref.novl, want.novl)
        torch.testing.assert_close(ref.cc.double(), want.cc, rtol=1e-6, atol=1e-6)
        assert ref.cc.dtype == torch.float32 and ref.novl.dtype == torch.int32


def test_reference_chunks_give_the_same_answer(monkeypatch):
    # the (reflection, partner) grid in many small chunks and column blocks
    from probixi.steps.pair_cc import reference

    offsets, plain, reindexed, partners = _crystals(30, 9, seed=2, sizes=(0, 80), n_slots=300)
    args = _calls(offsets, plain, reindexed, partners)[1]
    whole = STEP.run("reference", *args)
    monkeypatch.setattr(reference, "BUDGET", 37)
    monkeypatch.setattr(reference, "ACCUMULATORS", 50)
    pieces = STEP.run("reference", *args)
    assert torch.equal(whole.novl, pieces.novl)
    torch.testing.assert_close(whole.cc, pieces.cc, rtol=1e-6, atol=1e-7)


def test_facade_is_the_step_reference():
    from probixi.ambigator import _pair_cc_reference

    offsets, plain, reindexed, partners = _crystals(10, 4, seed=3, sizes=(5, 50), n_slots=100)
    args = _calls(offsets, plain, reindexed, partners)[0]
    cc, novl = _pair_cc_reference(*args[:-1], 3)
    ref = STEP.run("reference", *args)
    assert torch.equal(cc, ref.cc) and torch.equal(novl, ref.novl)


# -- edge cases, every backend ----------------------------------------------------------------


def _edge_cases():
    cases = {}
    i32 = torch.int32
    # nothing at all, no partners, no reflections
    none, empty = torch.zeros(0, dtype=i32), torch.zeros(0)
    cases["no crystals"] = (torch.zeros(1, dtype=i32), none, empty, none, none, empty,
                            torch.zeros((0, 5), dtype=i32), Params(3))
    o, p, r, pt = _crystals(6, 0, seed=4)
    cases["no partners"] = _calls(o, p, r, pt)[0]
    o, p, r, pt = _crystals(7, 3, seed=5, sizes=(0, 0))
    cases["empty runs"] = _calls(o, p, r, pt)[0]
    # one crystal, its own partner: CC 1 in every populated group
    o, p, r, _ = _crystals(1, 1, seed=6, sizes=(300, 300))
    cases["one crystal"] = _calls(o, p, r, torch.zeros((1, 2), dtype=i32))[0]
    # runs far beyond any old cap, and around powers of two, against each other
    lengths = [70_000, 65_536, 65_537, 129, 128, 127, 1, 0]
    g = torch.Generator().manual_seed(8)
    runs = [torch.randperm(200_000, generator=g)[:m].sort().values for m in lengths]
    keys = torch.cat(runs).to(i32)
    vals = (torch.rand(len(keys), generator=g) * 100.0 + 1.0).float()
    vals_b = vals * (1.0 + 0.2 * torch.randn(len(keys), generator=g))
    grp = torch.randint(0, 3, (len(keys),), generator=g, dtype=i32)
    off = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=i32)
    pt = torch.tensor([[(i + s) % 8 for s in range(8)] for i in range(8)], dtype=i32)
    cases["long runs"] = (off, keys, vals, grp, keys, vals_b, pt, Params(3))
    # more groups than one pass of the Triton kernel takes; masked groups
    o, p, r, pt = _crystals(30, 20, seed=9, n_groups=20, masked=0.2, sizes=(50, 300))
    cases["20 groups, masked"] = _calls(o, p, r, pt, n_groups=20)[1]
    o, p, r, pt = _crystals(30, 20, seed=14, n_groups=4, sizes=(50, 300))
    cases["groups beyond n_groups"] = _calls(o, p, r, pt, n_groups=2)[0]
    # int64 keys beyond int32, int64 offsets that do not start at 0, trailing rows
    o, p, r, pt = _crystals(25, 15, seed=10, key_dtype=torch.int64, key_base=3 << 40)
    pad = 17
    o64 = o.to(torch.int64) + pad

    def shift(t, fill):
        return torch.cat([torch.full((pad,), fill, dtype=t.dtype), t, torch.full((11,), fill, dtype=t.dtype)])

    cases["int64, offset runs"] = (o64, shift(r[0], 1 << 62), shift(r[1], 1e6), shift(r[2], 0),
                                   shift(p[0], -(1 << 62)), shift(p[1], -1e6), pt.to(torch.int64), Params(3))
    # degenerate values: constant runs, NaN and inf outside the shared keys, one shared
    off = torch.tensor([0, 6, 12, 15, 19], dtype=i32)
    keys = torch.tensor([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 2, 2, 9], dtype=i32)
    vals = torch.tensor([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0, 2.0, 4.0, 3.0, 9.0, 1.7,
                         float("nan"), float("inf"), 5.0, 1.0, 2.0, 3.0, 8.0])
    grp = torch.zeros(len(keys), dtype=i32)
    pt = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=i32)
    cases["degenerate"] = (off, keys, vals, grp, keys, vals, pt, Params(1))
    # float64 values, int64 partners
    o, p, r, pt = _crystals(30, 10, seed=11)
    cases["float64"] = (o, r[0], r[1].double(), r[2], p[0], p[1].double(), pt.long(), Params(3))
    return cases


EDGES = _edge_cases()


def test_reference_edge_cases_match_a_direct_computation():
    for label, args in EDGES.items():
        if label == "long runs":
            continue  # 64 pairs of 65k-reflection runs: compared against the kernels below
        ref = STEP.run("reference", *args)
        want = _direct(*args)
        assert torch.equal(ref.novl, want.novl), label
        torch.testing.assert_close(ref.cc.double(), want.cc, rtol=1e-6, atol=1e-6, msg=label)
    one = STEP.run("reference", *EDGES["one crystal"])
    assert one.novl.tolist() == [[300, 300]] and torch.allclose(one.cc, torch.ones(1, 2))


@pytest.mark.parametrize("backend", KERNELS)
@pytest.mark.parametrize("label", list(EDGES))
def test_kernel_edge_cases_match_the_reference(backend, label):
    args = _to(EDGES[label], DEVICE[backend])
    _check(STEP.run("reference", *args), STEP.run(backend, *args), f"{backend} {label}")


# -- realistic inputs, every backend ------------------------------------------------------------


SIZES = [
    pytest.param("triton", 400, 200, marks=KERNELS[0].marks),
    pytest.param("triton", 3000, 1000, marks=KERNELS[0].marks),
    pytest.param("rust", 400, 200, marks=KERNELS[1].marks),
    pytest.param("rust", 1000, 400, marks=KERNELS[1].marks),
]


@pytest.mark.parametrize("backend,n,n_partners", SIZES)
def test_kernels_match_the_reference_on_ambigator_inputs(backend, n, n_partners):
    offsets, plain, reindexed, partners = _crystals(n, n_partners, seed=n, sizes=(20, 400), masked=0.02)
    for which, args in zip(("plain", "reindexed"), _calls(offsets, plain, reindexed, partners)):
        args = _to(args, DEVICE[backend])
        _check(STEP.run("reference", *args), STEP.run(backend, *args), f"{backend} {n}x{n_partners} {which}")


@pytest.mark.parametrize("backend", KERNELS)
def test_the_policy_runs_the_kernel(backend):
    from probixi._env import Env, use_env

    args = _to(_calls(*_crystals(50, 10, seed=12))[0], DEVICE[backend])
    with use_env(Env()), use_backends("auto", fallback="error"):
        out = STEP(*args)
    _check(STEP.run("reference", *args), out, f"{backend} via the plan")
    assert f"pair_cc/{backend}" in steps.counters()["calls"]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["reference", "triton"])
def test_no_host_sync_on_cuda(backend):
    args = _to(_calls(*_crystals(200, 64, seed=13, sizes=(0, 300)))[1], "cuda")
    STEP.run(backend, *args)  # compile outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        STEP.run(backend, *args)
    finally:
        torch.cuda.set_sync_debug_mode(0)


# -- the ambiguity resolution through each backend ------------------------------------------------


@pytest.mark.parametrize("backend", KERNELS)
def test_ambigator_resolves_alike_through_each_backend(backend, tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    from test_ambigator import _twinned_database

    from probixi._env import Env, use_env
    from probixi.ambigator import Ambigator

    path = tmp_path / "run.duckdb"
    _twinned_database(path, n_crystals=120)
    amb = Ambigator(path, symmetry="3", apparent="321", device=DEVICE[backend])
    loaded = amb._load()
    # on CUDA, _load's scatters make each load differ in the last bits (and in
    # the group of merged equivalents): every backend gets this one load
    monkeypatch.setattr(amb, "_load", lambda: loaded)
    _, offsets, plain, reindexed, n_groups = loaded
    n = len(offsets) - 1
    partners = torch.stack([torch.randperm(n - 1)[:60] for _ in range(n)])
    partners += partners >= torch.arange(n).unsqueeze(1)
    partners = partners.to(DEVICE[backend], torch.int32)
    for which, left in (("plain", plain), ("reindexed", reindexed)):
        args = (offsets, *left, plain[0], plain[1], partners, Params(n_groups))
        _check(STEP.run("reference", *args), STEP.run(backend, *args), f"{backend} ambigator {which}")
    with use_backends("reference"):
        want = amb.resolve(ncorr=60, seed=1)
    with use_env(Env()), use_backends("auto", fallback="error"):
        got = amb.resolve(ncorr=60, seed=1)
    assert f"pair_cc/{backend}" in steps.counters()["calls"]
    assert torch.equal(got.assignments, want.assignments)
    assert [h[0] for h in got.history] == [h[0] for h in want.history]
    np.testing.assert_allclose([h[1:] for h in got.history], [h[1:] for h in want.history], rtol=1e-5)
