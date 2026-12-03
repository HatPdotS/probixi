"""The candidate-stage steps rank, take and first_pass: the references against
the functions they replace and their contracts, and each kernel (Triton on
CUDA, Rust on the CPU) against the reference, exactly, on synthetic inputs
with edge cases: empty, one item, sizes far past any block, ties, NaN, -0,
-inf, padding, no eligible candidate."""

from __future__ import annotations

import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.indexer import candidates
from probixi.steps import _capture
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.rank import Params as RankParams
from probixi.steps.take import Params as TakeParams

CUDA = torch.cuda.is_available()
RUST = has("candidates_rank_f32") is None and has("candidates_take") is None and has("candidates_first_pass") is None
KERNELS = [
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", "cpu", marks=pytest.mark.skipif(not RUST, reason=f"rust: {has('candidates_rank_f32')}")),
]
#: what each kernel test measured, printed at the end (-s or -rA)
MEASURED: list[str] = []


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()
    _capture.configure()


# -- the functions the steps replace (indexer/candidates.py before the steps) ------


def _old_rank(soft, rmsd, n_indexed, valid, min_indexed):
    rmsd_max = torch.where(valid, rmsd, 0.0).amax(-1, keepdim=True).clamp_min(1e-12)
    score = soft - rmsd / (rmsd_max * 1e3)
    score = torch.where(valid, score, -torch.inf)
    by_score = torch.argsort(score, dim=-1, descending=True)
    eligible = (valid & (n_indexed >= min_indexed)).gather(-1, by_score)
    regroup = torch.argsort((~eligible).to(torch.int8), dim=-1, stable=True)
    return by_score.gather(-1, regroup), eligible.sum(-1)


def _old_take(order, n_eligible, start, count):
    k = order.shape[-1]
    ranks = torch.arange(start, start + count, device=order.device)
    return order[:, ranks.clamp_max(k - 1)], ranks[None, :] < n_eligible[:, None]


def _old_first_pass(passed):
    return torch.argmax(passed.to(torch.int8), dim=-1), passed.any(-1)


# -- inputs ---------------------------------------------------------------------------


def _rank_inputs(F, K, seed=0, dtype=torch.float32, ties=False, nan=False, special=False, p_valid=0.85,
                 int32=False):
    g = torch.Generator().manual_seed(seed)
    if ties:  # few distinct values: many exact ties of score
        soft = torch.randint(0, 4, (F, K), generator=g).to(dtype)
        rmsd = torch.randint(0, 3, (F, K), generator=g).to(dtype) * 0.01
    else:
        soft = (torch.rand(F, K, generator=g, dtype=torch.float64) * 40).to(dtype)
        rmsd = (torch.rand(F, K, generator=g, dtype=torch.float64) * 0.02).to(dtype)
    if nan:
        soft[torch.rand(F, K, generator=g) < 0.05] = torch.nan
        rmsd[torch.rand(F, K, generator=g) < 0.02] = torch.nan
    if special:
        soft[torch.rand(F, K, generator=g) < 0.05] = -torch.inf
        soft[torch.rand(F, K, generator=g) < 0.05] = -0.0
        soft[torch.rand(F, K, generator=g) < 0.05] = torch.inf
        rmsd[torch.rand(F, K, generator=g) < 0.03] = torch.inf
    valid = torch.rand(F, K, generator=g) < p_valid
    n_indexed = torch.randint(0, 15, (F, K), generator=g).to(torch.int32 if int32 else torch.int64)
    return soft, rmsd, n_indexed, valid


RANK_CASES = {
    "frames of 128": dict(F=37, K=128),
    "ties": dict(F=50, K=64, ties=True),
    "nan": dict(F=40, K=50, nan=True),
    "inf, -inf, -0": dict(F=40, K=50, ties=True, special=True),
    "float64": dict(F=20, K=100, dtype=torch.float64),
    "float64 ties and nan": dict(F=20, K=100, dtype=torch.float64, ties=True, nan=True, special=True),
    "int32 counts": dict(F=9, K=33, int32=True),
    "one candidate": dict(F=5, K=1),
    "one frame": dict(F=1, K=77),
    "no frames": dict(F=0, K=12),
    "no candidates": dict(F=6, K=0),
    "all padding": dict(F=4, K=20, p_valid=0.0),
    "a frame of 10000": dict(F=2, K=10_000, ties=True),
    "70000 frames": dict(F=70_000, K=3),
}


def _take_inputs(F, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    order = torch.argsort(torch.rand(F, K, generator=g), dim=-1)
    n_eligible = torch.randint(0, K + 1, (F,), generator=g)
    return order, n_eligible


TAKE_CASES = {
    "first rank": dict(F=30, K=64, start=0, count=1),
    "a chunk": dict(F=30, K=64, start=8, count=8),
    "past the end": dict(F=30, K=10, start=7, count=9),
    "start past K": dict(F=5, K=10, start=25, count=3),
    "no ranks": dict(F=5, K=10, start=0, count=0),
    "no frames": dict(F=0, K=10, start=0, count=4),
    "no candidates": dict(F=4, K=0, start=0, count=3),
    "one": dict(F=1, K=1, start=0, count=1),
    "3 million": dict(F=1000, K=3000, start=5, count=3000),
}

FIRST_CASES = {
    "one column": dict(F=50, R=1),
    "a chunk": dict(F=60, R=8),
    "300 columns": dict(F=40, R=300, p=0.004),
    "5000 columns": dict(F=7, R=5000, p=0.0005),
    "no columns": dict(F=5, R=0),
    "no frames": dict(F=0, R=4),
    "none passed": dict(F=10, R=16, p=0.0),
    "all passed": dict(F=10, R=16, p=1.0),
    "200000 frames": dict(F=200_000, R=1),
}


def _passed(F, R, p=0.2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(F, R, generator=g) < p


# -- the references -------------------------------------------------------------------


def test_rank_reference_matches_the_old_function_where_it_was_defined():
    # no exact ties of score: the old non-stable sort had one answer there
    for seed in range(5):
        soft, rmsd, n, valid = _rank_inputs(23, 64, seed=seed, p_valid=1.0)
        out = steps.get("rank").run("reference", soft, rmsd, n, valid, RankParams(6))
        order, n_eligible = _old_rank(soft, rmsd, n, valid, 6)
        assert torch.equal(out.order, order) and torch.equal(out.n_eligible, n_eligible)


def test_rank_order_is_total():
    soft = torch.tensor([[1.0, float("nan"), 2.0, 2.0, -0.0, 0.0, float("nan"), 5.0, 9.0]])
    rmsd = torch.zeros_like(soft)
    valid = torch.tensor([[True, True, True, True, True, True, True, True, False]])
    n = torch.tensor([[9, 9, 9, 9, 9, 9, 9, 1, 9]])
    out = steps.get("rank").run("reference", soft, rmsd, n, valid, RankParams(6))
    # eligible: NaN first (in index order), then by score, equal scores (2, 2 and
    # -0, 0) in index order; then the ineligible 7 and the padding 8
    assert out.order[0].tolist() == [1, 6, 2, 3, 0, 4, 5, 7, 8]
    assert out.n_eligible.tolist() == [7]


def test_rank_rmsd_breaks_near_ties_only():
    soft = torch.tensor([[5.0, 5.0, 4.9, 5.0]])
    rmsd = torch.tensor([[0.02, 0.01, 0.0, float("nan")]])
    valid = torch.tensor([[True, True, True, False]])  # padding's NaN rmsd is never read
    r = steps.get("rank").run("reference", soft, rmsd, torch.full((1, 4), 10), valid, RankParams(6))
    assert r.order[0].tolist() == [1, 0, 2, 3]


@pytest.mark.parametrize("case", ["no frames", "no candidates", "one candidate", "all padding"])
def test_rank_reference_edges(case):
    kw = RANK_CASES[case]
    soft, rmsd, n, valid = _rank_inputs(**kw)
    out = steps.get("rank").run("reference", soft, rmsd, n, valid, RankParams(6))
    F, K = kw["F"], kw["K"]
    assert out.order.shape == (F, K) and out.order.dtype == torch.int64
    assert out.n_eligible.shape == (F,) and out.n_eligible.dtype == torch.int64
    assert torch.equal(out.order.sort(-1).values, torch.arange(K).expand(F, K))
    assert torch.equal(out.n_eligible, (valid & (n >= 6)).sum(-1))


@pytest.mark.parametrize("case", sorted(TAKE_CASES))
def test_take_reference_matches_the_old_function(case):
    kw = dict(TAKE_CASES[case])
    start, count = kw.pop("start"), kw.pop("count")
    order, n_eligible = _take_inputs(**kw)
    out = steps.get("take").run("reference", order, n_eligible, TakeParams(start, count))
    assert out.index.shape == out.real.shape == (kw["F"], count)
    assert out.real.dtype == torch.bool and out.index.dtype == order.dtype
    if kw["K"] == 0:
        assert not out.real.any() and not out.index.any()
        return
    index, real = _old_take(order, n_eligible, start, count)
    assert torch.equal(out.index, index) and torch.equal(out.real, real)


def test_take_refuses_negative_ranks():
    order, n_eligible = _take_inputs(3, 4)
    with pytest.raises(ValueError):
        steps.get("take").run("reference", order, n_eligible, TakeParams(-1, 2))


@pytest.mark.parametrize("case", sorted(FIRST_CASES))
def test_first_pass_reference_matches_the_old_function(case):
    passed = _passed(**FIRST_CASES[case])
    out = steps.get("first_pass").run("reference", passed)
    assert out.col.shape == out.hit.shape == (passed.shape[0],)
    if passed.shape[1] == 0:
        assert not out.hit.any() and not out.col.any()
        return
    col, hit = _old_first_pass(passed)
    assert torch.equal(out.col, col) and torch.equal(out.hit, hit)


def test_the_old_functions_call_the_steps():
    soft, rmsd, n, valid = _rank_inputs(8, 16, ties=True)
    with steps.use_backends("reference"):
        ranked = candidates.rank(soft, rmsd, n, valid, 6)
        index, real = candidates.take(ranked, 2, 3)
        col, hit = candidates.first_pass(real)
    ref = steps.get("rank").run("reference", soft, rmsd, n, valid, RankParams(6))
    assert isinstance(ranked, candidates.Ranked) and torch.equal(ranked.order, ref.order)
    t = steps.get("take").run("reference", ref.order, ref.n_eligible, TakeParams(2, 3))
    assert torch.equal(index, t.index) and torch.equal(real, t.real)
    assert torch.equal(col, steps.get("first_pass").run("reference", real).col)
    calls = steps.counters()["calls"]
    assert {"rank/reference", "take/reference", "first_pass/reference"} <= set(calls)


def test_the_kernels_refuse_only_dtypes():
    from probixi.steps.first_pass import rust as fr, triton as ft
    from probixi.steps.rank import rust as rr, triton as rt
    from probixi.steps.take import rust as tr, triton as tt

    soft, rmsd, n, valid = _rank_inputs(1000, 300)
    for m in (rr, rt):
        assert m.accepts(soft, rmsd, n, valid, RankParams(6)).mask is None
        assert m.accepts(soft.half(), rmsd.half(), n, valid, RankParams(6)).mask is False
        assert m.accepts(soft, rmsd.double(), n, valid, RankParams(6)).mask is False
        assert m.accepts(soft, rmsd, n.to(torch.int16), valid, RankParams(6)).mask is False
        assert m.accepts(soft.requires_grad_(), rmsd, n, valid, RankParams(6)).mask is False
        soft = soft.detach()
    order, n_eligible = _take_inputs(1000, 3000)
    for m in (tr, tt):
        assert m.accepts(order, n_eligible, TakeParams(0, 10_000)).mask is None
        assert m.accepts(order.int(), n_eligible, TakeParams(0, 1)).mask is False
    for m in (fr, ft):
        assert m.accepts(_passed(1000, 1000, 0.0)).mask is None
        assert m.accepts(_passed(3, 4).to(torch.uint8)).mask is False


# -- the kernels against the reference ----------------------------------------------------


def _check(step, backend, args, label):
    s = steps.get(step)
    ref = s.run("reference", *args)
    out = s.run(backend, *args)
    for f in ref._fields:
        r, o = getattr(ref, f), getattr(out, f)
        assert o.dtype == r.dtype and o.device == r.device, (f, o.dtype, r.dtype, o.device, r.device)
    res = compare(ref, out, s.compare)
    for field, r in res.items():
        assert r["failed"] == 0, (step, label, field, r)
    MEASURED.append(f"{step}/{backend} {label}: " + ", ".join(
        f"{field} {r['failed']}/{r['n']} differ" for field, r in res.items()))


@pytest.mark.parametrize("backend, device", KERNELS)
@pytest.mark.parametrize("case", list(RANK_CASES))
def test_rank_kernel_matches_the_reference(backend, device, case):
    kw = RANK_CASES[case]
    soft, rmsd, n, valid = (t.to(device) for t in _rank_inputs(**kw))
    for min_indexed in (6, 0, -1, 2**40):
        _check("rank", backend, (soft, rmsd, n, valid, RankParams(min_indexed)), f"{case}, min_indexed {min_indexed}")


@pytest.mark.parametrize("backend, device", KERNELS)
@pytest.mark.parametrize("case", list(TAKE_CASES))
def test_take_kernel_matches_the_reference(backend, device, case):
    kw = dict(TAKE_CASES[case])
    start, count = kw.pop("start"), kw.pop("count")
    order, n_eligible = (t.to(device) for t in _take_inputs(**kw))
    _check("take", backend, (order, n_eligible, TakeParams(start, count)), case)


@pytest.mark.parametrize("backend, device", KERNELS)
@pytest.mark.parametrize("case", list(FIRST_CASES))
def test_first_pass_kernel_matches_the_reference(backend, device, case):
    passed = _passed(**FIRST_CASES[case]).to(device)
    _check("first_pass", backend, (passed,), case)


@pytest.mark.parametrize("backend, device", KERNELS)
def test_the_steps_dispatch_to_the_kernel(backend, device):
    soft, rmsd, n, valid = (t.to(device) for t in _rank_inputs(12, 40, ties=True))
    with use_env(Env()):
        ranked = candidates.rank(soft, rmsd, n, valid, 6)
        index, real = candidates.take(ranked, 0, 4)
        candidates.first_pass(real)
    calls = steps.counters()["calls"]
    assert {f"rank/{backend}", f"take/{backend}", f"first_pass/{backend}"} <= set(calls), calls
    assert not steps.counters()["fallbacks"]


@pytest.mark.parametrize("backend, device", KERNELS)
def test_the_chunked_selection_runs_on_the_kernel(backend, device):
    # rank, then take chunks of R and select, as _build_indexing_results does
    soft, rmsd, n, valid = (t.to(device) for t in _rank_inputs(300, 90, ties=True, seed=4))
    ok = (torch.rand(300, 90, generator=torch.Generator().manual_seed(5)) < 0.1).to(device)
    picks = {}
    for b in ("reference", backend):
        ranked = steps.get("rank").run(b, soft, rmsd, n, valid, RankParams(6))
        chosen = torch.full((300,), -1, dtype=torch.long, device=device)
        for start in range(0, 90, 7):
            index, real = steps.get("take").run(b, ranked.order, ranked.n_eligible, TakeParams(start, 7))
            passed = real & ok.gather(1, index) & (chosen < 0)[:, None]
            col, hit = steps.get("first_pass").run(b, passed)
            chosen = torch.where(hit, index.gather(1, col[:, None])[:, 0], chosen)
        picks[b] = chosen
    assert torch.equal(picks["reference"], picks[backend])


def test_report_measured():
    # the kernel comparisons above: every field exact (discrete outputs)
    for line in MEASURED:
        print(line)
