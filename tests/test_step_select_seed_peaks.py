"""select_seed_peaks: the torch reference against the old
``Indexer._seed_keep_indices`` (``torch.topk``) and against its own contract
(ties in index order, NaN, infinities, signed zeros, shapes), and the Triton
(CUDA) and Rust (CPU) kernels against the reference on synthetic frames: no
peak, one peak, N at and just past the cap, a PAL-sized frame, 10^6 peaks,
caps from 1 to N - 1, every intensity equal, integer intensities (ties
everywhere), NaN, infinities and signed zeros, sorted inputs, the |q| branch,
float32 and float64, strided inputs. The order is total, so the index and the
flag must be exactly equal (step-backends.md §9: no near-tie exemption is
needed). Measured agreement is printed per kernel (run with ``-s``)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.indexer.indexer import Indexer
from probixi.steps import FallbackWarning, use_backends
from probixi.steps._capture import compare
from probixi.steps._native import has
from probixi.steps.select_seed_peaks import ALL, BRIGHTEST, NEAREST, STEP, Params, branch
from probixi.steps.select_seed_peaks import replay as adapters
from probixi.steps.select_seed_peaks.reference import nearness, ordered

CUDA = torch.cuda.is_available()
RUST = has("select_seed_peaks_bright_f32") is None
MPS = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
KERNELS = [
    pytest.param("triton", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
    pytest.param("rust", marks=pytest.mark.skipif(not RUST, reason=str(has("select_seed_peaks_bright_f32")))),
]
DEVICE = {"triton": "cuda", "rust": "cpu", "reference": "cpu"}


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()


def _old(q, intensities, cap):
    """``Indexer._seed_keep_indices`` before the step: torch.topk."""
    n = q.shape[0]
    if cap <= 0 or n <= cap:
        return None
    if intensities is not None and intensities.shape[0] == n:
        return torch.topk(intensities, k=cap).indices
    return torch.topk(torch.linalg.vector_norm(q, dim=-1), k=cap, largest=False).indices


def _q(n, gen, dtype=torch.float32):
    # reciprocal-space peaks of an X-ray frame: |q| up to about 0.6 1/A
    q = (torch.rand((n, 3), generator=gen, dtype=torch.float64) - 0.5) * 1.2
    return q.to(dtype)


def _bright(n, gen, dtype=torch.float32):
    # summed intensities spanning five decades, a few negative
    i = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(0.0, 11.5, generator=gen))
    i[torch.rand(n, generator=gen) < 0.05] *= -0.01
    return i.to(dtype)


def _case(name, dtype=torch.float32):
    """(q, intensities, params) of a synthetic frame."""
    g = torch.Generator().manual_seed(sum(map(ord, name)))
    n = {
        "empty": 0, "one": 1, "at_cap": 80, "past_cap": 81, "pal": 533, "cap_one": 533,
        "cap_n_minus_1": 5000, "large": 1_000_000, "large_cap": 200_000, "all_equal": 1000,
        "integer": 5000, "special": 4000, "ascending": 300_000, "descending": 300_000,
        "cap_zero": 533, "cap_negative": 533, "near": 3000, "near_special": 3000,
        "near_mismatch": 600, "near_large": 1_000_000, "strided": 2000, "near_strided": 2000,
    }[name]
    q, inten, cap = _q(n, g, dtype), _bright(n, g, dtype), 80
    if name == "cap_one":
        cap = 1
    elif name == "cap_n_minus_1":
        cap = n - 1
    elif name == "large_cap":
        cap = 150_000
    elif name == "all_equal":
        inten = torch.full((n,), 5.0, dtype=dtype)
    elif name == "integer":
        inten = torch.randint(0, 40, (n,), generator=g).to(dtype)
    elif name == "special":
        pick = torch.randint(0, 9, (n,), generator=g)
        values = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0, 1e-40, -1e-40, 3.0, -3.0],
                              dtype=torch.float64).to(dtype)
        inten = torch.where(torch.rand(n, generator=g) < 0.5, values[pick], inten)
    elif name == "ascending":
        inten = torch.arange(n, dtype=dtype)
    elif name == "descending":
        inten = -torch.arange(n, dtype=dtype)
    elif name == "cap_zero":
        cap = 0
    elif name == "cap_negative":
        cap = -5
    elif name in ("near", "near_large"):
        inten = None
    elif name == "near_special":
        inten = None
        q[::7] = q[3]  # equal |q|: ties broken by index
        q[1::11] = 0.0
        q[2::13, 1] = -0.0
        q[5::17, 2] = float("nan")
        q[6::19, 0] = float("inf")
    elif name == "near_mismatch":
        inten = inten[:-1]  # ignored: chosen by |q|
    elif name == "strided":
        q = _q(2 * n, g, dtype)[::2]
        inten = _bright(3 * n, g, dtype)[::3]
    elif name == "near_strided":
        q = _q(n, g, dtype).t().contiguous().t()  # column-major
        inten = None
    return q, inten, Params(cap)


CASES = [
    "empty", "one", "at_cap", "past_cap", "pal", "cap_one", "cap_n_minus_1", "large", "large_cap",
    "all_equal", "integer", "special", "ascending", "descending", "cap_zero", "cap_negative",
    "near", "near_special", "near_mismatch", "near_large", "strided", "near_strided",
]


# -- the reference ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_matches_topk_where_values_differ(dtype):
    g = torch.Generator().manual_seed(7)
    facade = SimpleNamespace(seed=SimpleNamespace(max_seed_peaks=80))
    for n in (0, 4, 79, 80, 81, 533, 5000):
        q, inten = _q(n, g, dtype), _bright(n, g, dtype)
        for i in (inten, None, inten[:-1] if n else None):
            old = _old(q, i, 80)
            new = Indexer._seed_keep_indices(facade, q, i)
            assert (old is None) == (new is None) == (n <= 80)
            if old is not None:
                assert new.dtype == torch.int64 and torch.equal(new, old), (n, i is None)


def test_reference_contract():
    s = STEP.reference
    q = torch.zeros((6, 3))
    # brightest first, equal intensities in index order, NaN above +inf, -0.0 == +0.0
    inten = torch.tensor([1.0, float("nan"), 0.0, float("inf"), -0.0, 1.0])
    out = s(q, inten, Params(5))
    assert out.index.tolist() == [1, 3, 0, 5, 2] and bool(out.capped)
    assert s(q, inten, Params(6)).index.tolist() == list(range(6))
    assert not bool(s(q, inten, Params(6)).capped)
    assert s(q, inten, Params(0)).index.tolist() == list(range(6))
    assert s(q[:0], inten[:0], Params(80)).index.shape == (0,)
    # lowest |q| first, NaN last, equal |q| in index order; intensities of
    # another length are ignored
    q = torch.tensor([[0.3, 0, 0], [float("nan"), 0, 0], [0, -0.1, 0], [0, 0, 0.1], [0, 0, 0], [0.2, 0, 0]])
    for i in (None, torch.ones(5)):
        assert s(q, i, Params(5)).index.tolist() == [4, 2, 3, 5, 0]
    assert branch(q, None, Params(5)) == NEAREST and branch(q, torch.ones(6), Params(5)) == BRIGHTEST
    assert branch(q, None, Params(6)) == ALL
    # the keys
    x = torch.tensor([-float("inf"), -2.0, -1e-45, -0.0, 0.0, 1e-45, 2.0, float("inf"), float("nan")])
    for k in (ordered(x), ordered(x.double())):
        assert k.dtype == torch.int64 and k[3] == k[4] and k[-1] == 2**63 - 1
        steps_up = k[1:] - k[:-1]
        assert (steps_up[:3] > 0).all() and steps_up[3] == 0 and (steps_up[4:] > 0).all()
    assert ordered(torch.tensor([3, -2])).tolist() == [3, -2]
    assert torch.equal(nearness(q.double()).argsort(stable=True), nearness(q).argsort(stable=True))


@pytest.mark.skipif(not MPS, reason="needs MPS")
@pytest.mark.parametrize("name", ["pal", "integer", "special", "near", "near_special", "near_mismatch", "all_equal"])
def test_reference_on_mps_matches_cpu(name):
    q, inten, params = _case(name)
    ref = STEP.reference(q, inten, params)
    out = STEP.reference(q.to("mps"), inten.to("mps") if inten is not None else None, params)
    assert out.index.device.type == "mps"
    assert torch.equal(out.index.cpu(), ref.index) and bool(out.capped.cpu()) == bool(ref.capped)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", CASES)
def test_reference_on_cuda_matches_cpu(name):
    q, inten, params = _case(name)
    ref = STEP.reference(q, inten, params)
    out = STEP.reference(q.cuda(), inten.cuda() if inten is not None else None, params)
    assert torch.equal(out.index.cpu(), ref.index) and bool(out.capped.cpu()) == bool(ref.capped)


# -- the kernels ---------------------------------------------------------------------------

_measured: dict = {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_matches_reference(kernel, name, dtype):
    q, inten, params = _case(name, dtype)
    ref = STEP.run("reference", q, inten, params)
    dev = DEVICE[kernel]
    q_k, i_k = q.to(dev), inten.to(dev) if inten is not None else None
    assert STEP.backends and __import__(STEP.backends[kernel], fromlist=["accepts"]).accepts(q_k, i_k, params).mask is None
    out = STEP.run(kernel, q_k, i_k, params)
    assert out.index.dtype == torch.int64 and out.index.device.type == dev
    assert out.capped.dtype == torch.bool and out.capped.shape == ()
    # the reference ran on the CPU: compare there
    res = compare(ref, type(out)(*(t.cpu() for t in out)), STEP.compare)
    acc = _measured.setdefault((kernel, str(dtype)), dict(calls=0, values=0, failed=0))
    acc["calls"] += 1
    acc["values"] += res["index"]["n"]
    acc["failed"] += res["index"]["failed"] + res["capped"]["failed"]
    assert torch.equal(out.index.cpu(), ref.index), (name, res)
    assert bool(out.capped) == bool(ref.capped)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_runs_through_the_plan(kernel):
    q, inten, params = _case("pal")
    dev = DEVICE[kernel]
    with use_env(Env(native=None) if kernel == "rust" else Env()):
        out = STEP(q.to(dev), inten.to(dev), params)
        assert torch.equal(out.index.cpu(), STEP.reference(q, inten, params).index)
        assert f"select_seed_peaks/{kernel}" in steps.counters()["calls"]
        # an intensity dtype the kernels do not rank goes to the reference
        ints = (inten * 10).to(torch.int64).to(dev)
        with pytest.warns(FallbackWarning, match="intensities of torch.int64"):
            out = STEP(q.to(dev), ints, params)
        assert torch.equal(out.index.cpu(), STEP.reference(q, ints.cpu(), params).index)
        with use_backends(fallback="error"), pytest.raises(steps.FallbackError):
            STEP(q.to(dev), ints, params)
        # where nothing is ranked the kernel takes any dtype
        assert STEP(q.to(dev)[:10], ints[:10], params).index.tolist() == list(range(10))


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_ignores_gradients(kernel):
    q, inten, params = _case("near")
    dev = DEVICE[kernel]
    qg = q.to(dev).requires_grad_(True)
    out = STEP.run(kernel, qg, None, params)
    assert torch.equal(out.index.cpu(), STEP.reference(q, None, params).index)


def test_measured_agreement_summary():
    # one line per kernel and dtype: calls, indices compared, disagreements
    for (kernel, dtype), acc in sorted(_measured.items()):
        print(f"select_seed_peaks {kernel} {dtype}: {acc['calls']} calls, {acc['values']} indices, "
              f"{acc['failed']} differ")
        assert acc["failed"] == 0


# -- the recorded calls (bench/capture/main/<set>/select_seed_peaks, on merlin) ----------------


def _captures():
    root = os.environ.get("PROBIXI_CAPTURE_ROOT")
    root = Path(root) if root else Path(__file__).resolve().parents[3] / "bench" / "capture" / "main"
    return sorted(root.glob("*/select_seed_peaks")) if root.is_dir() else []


@pytest.mark.skipif(not _captures(), reason="no recorded calls here (bench/capture/main on merlin)")
@pytest.mark.parametrize("backend", ["reference", *KERNELS])
def test_recorded_calls(backend):
    fn = getattr(adapters, f"select_seed_peaks_{backend}")
    dev = DEVICE[backend]
    for folder in _captures():
        same = none = 0
        files = sorted(folder.glob("*.pt"))
        for path in files:
            rec = torch.load(path, weights_only=False)
            kw = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in rec["kwargs"].items()}
            out = fn(**kw)
            if rec["out"] is None:
                assert out is None, path
                none += 1
            else:
                assert out is not None and torch.equal(out.cpu(), rec["out"]), path
                same += 1
        print(f"select_seed_peaks {backend} on {folder.parent.name}: {len(files)} records, "
              f"{none} kept every peak, {same} indices equal")
