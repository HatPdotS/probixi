"""The step framework: policy, environment, plans, dispatch, fallbacks,
telemetry, capture; and the phase A steps against their references."""

from __future__ import annotations

import sys
import types
import warnings
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from probixi import steps
from probixi._env import Env, use_env
from probixi.kernels import Engine, _engine, select, use_engine
from probixi.steps import (
    Accept,
    FallbackError,
    FallbackWarning,
    Ragged,
    Step,
    _capture,
    _policy,
    use_backends,
)

CUDA = torch.cuda.is_available()


@pytest.fixture(autouse=True)
def _fresh_counters():
    steps.reset_counters()
    yield
    steps.reset_counters()
    _capture.configure()


# -- policy ---------------------------------------------------------------------


def test_policy_parses_defaults_overrides_and_strict():
    p = _policy.Policy.parse("auto,integrate=reference", "warn,refine_orientations=error")
    assert (p.backends, p.backends_for("integrate"), p.backends_for("lift")) == ("auto", "reference", "auto")
    assert (p.fallback_for("refine_orientations"), p.fallback_for("lift")) == ("error", "warn")
    s = _policy.Policy.parse("strict,lift=reference")
    assert (s.backends, s.fallback, s.backends_for("lift")) == ("auto", "error", "reference")
    assert _policy.Policy.parse("strict", "warn").fallback == "warn"
    with pytest.raises(ValueError, match="not one of"):
        _policy.Policy.parse("fast")
    with pytest.raises(ValueError, match="not one of"):
        _policy.Policy.parse("auto", "ignore")


def test_policy_from_environment(monkeypatch):
    monkeypatch.setenv("PROBIXI_ENGINE", "accelerated")
    assert (_policy._from_environment().backends, _policy._from_environment().fallback) == ("auto", "error")
    monkeypatch.setenv("PROBIXI_BACKENDS", "strict,lift=reference")
    p = _policy._from_environment()
    assert (p.fallback, p.backends_for("lift")) == ("error", "reference")
    monkeypatch.setenv("PROBIXI_FALLBACK", "warn")
    assert _policy._from_environment().fallback == "warn"
    monkeypatch.setenv("PROBIXI_ENGINE", "bogus")
    with pytest.raises(ValueError, match="PROBIXI_ENGINE"):
        _policy._from_environment()


def test_use_backends_nests_and_restores():
    before = steps.current_policy()
    with use_backends("reference"):
        assert steps.current_policy().backends == "reference"
        with use_backends(fallback="error,lift=warn"):
            p = steps.current_policy()
            assert (p.backends, p.fallback, p.fallback_for("lift")) == ("reference", "error", "warn")
        assert steps.current_policy().fallback == before.fallback
    assert steps.current_policy() == before


def test_legacy_engine_is_an_alias_of_the_policy():
    with use_engine(Engine.REFERENCE):
        assert steps.current_policy().backends == "reference"
        assert _engine.get() is Engine.REFERENCE
        assert select("forward", True) is None
    with use_engine("strict"):
        assert steps.current_policy().fallback == "error"
        assert _engine.get() is Engine.ACCELERATED
        with pytest.raises(FallbackError) as err:
            select("score", False)
        assert isinstance(err.value, RuntimeError)  # old callers catch RuntimeError
    with use_backends("auto,score=reference"):
        assert _engine.get("score") is Engine.REFERENCE
        assert _engine.get("noise") is Engine.AUTO

    @use_engine(Engine.REFERENCE)
    def decorated():
        return steps.current_policy().backends

    assert decorated() == "reference"


# -- environment ---------------------------------------------------------------------


def test_env_answers_given_kinds_and_rejects_unknown_ones():
    e = Env(triton="no compiler", native=None)
    assert e.why_not("triton") == "no compiler"
    assert e.available("native")
    assert e.describe()["backends"] == {"native": "available", "triton": "no compiler"}
    with pytest.raises(ValueError):
        Env(gpu=None)
    with pytest.raises(ValueError):
        e.why_not("gpu")


def test_env_is_lazy_and_does_not_import_torch_on_package_import():
    import subprocess

    code = "import sys, probixi, probixi.steps; e = probixi.env; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# -- a fake step on the CPU, with a Rust-kind kernel --------------------------------


class Out(NamedTuple):
    y: torch.Tensor
    by: list


def _modules(monkeypatch, accepts=None, available=None):
    # reference and "rust" kernel: double x; record which items each one saw
    seen = {"reference": [], "rust": []}

    def make(kind):
        def run(x, tags, scale=2.0):
            seen[kind].append(list(tags))
            return Out(x * scale, [kind] * len(tags))

        return run

    ref = types.ModuleType("fake_step_reference")
    ref.run = make("reference")
    kern = types.ModuleType("fake_step_rust")
    kern.run = make("rust")
    if accepts is not None:
        kern.accepts = accepts
    if available is not None:
        kern.available = available
    monkeypatch.setitem(sys.modules, "fake_step_reference", ref)
    monkeypatch.setitem(sys.modules, "fake_step_rust", kern)
    return seen


def _step(name="fake"):
    return Step(
        name,
        reference="fake_step_reference:run",
        backends={"rust": "fake_step_rust"},
        items="things",
        item_args=("x", "tags"),
    )


X = torch.arange(5, dtype=torch.float32)
TAGS = list("abcde")


def test_the_kernel_runs_when_it_takes_everything(monkeypatch):
    seen = _modules(monkeypatch)
    with use_env(Env(native=None)):
        out = _step()(X, TAGS)
    assert out.by == ["rust"] * 5 and torch.equal(out.y, X * 2)
    assert seen == {"reference": [], "rust": [TAGS]}
    assert steps.counters()["calls"] == {"fake/rust": dict(calls=1, items=5, seconds=0.0)}


def test_refused_items_go_to_the_reference_in_order(monkeypatch):
    seen = _modules(monkeypatch, accepts=lambda x, tags, scale=2.0: Accept.items([t in "ace" for t in tags], "odd ones"))
    with use_env(Env(native=None)), pytest.warns(FallbackWarning, match="odd ones"):
        out = _step()(X, TAGS)
    assert out.by == ["rust", "reference", "rust", "reference", "rust"]
    assert torch.equal(out.y, X * 2)
    assert seen == {"reference": [["b", "d"]], "rust": [["a", "c", "e"]]}
    c = steps.counters()
    assert c["calls"]["fake/rust"]["items"] == 3 and c["calls"]["fake/reference"]["items"] == 2
    assert c["fallbacks"] == [dict(step="fake", backend="rust", device="cpu", reason="odd ones", items=2)]


def test_a_fallback_warns_once_and_counts_every_item(monkeypatch):
    _modules(monkeypatch, accepts=lambda *a, **k: Accept.none("too big"))
    step = _step()
    with use_env(Env(native=None)):
        with pytest.warns(FallbackWarning):
            step(X, TAGS)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            step(X, TAGS)
    assert steps.counters()["fallbacks"][0]["items"] == 10


def test_fallback_error_raises_before_anything_runs(monkeypatch):
    seen = _modules(monkeypatch, accepts=lambda x, tags, scale=2.0: Accept.items([True, False, True, True, True], "one"))
    with use_env(Env(native=None)), use_backends(fallback="error"):
        with pytest.raises(FallbackError, match="fake: rust on cpu cannot take 1 item"):
            _step()(X, TAGS)
    assert seen == {"reference": [], "rust": []}
    with use_env(Env(native=None)), use_backends(fallback="warn,fake=error"), pytest.raises(FallbackError):
        _step()(X, TAGS)


def test_an_unavailable_kernel_is_a_fallback_and_reference_by_policy_is_not(monkeypatch):
    seen = _modules(monkeypatch)
    step = _step()
    with use_env(Env(native="probixi_native is not installed")):
        with pytest.warns(FallbackWarning, match="not installed"):
            assert step(X, TAGS).by == ["reference"] * 5
        with use_backends(fallback="error"), pytest.raises(FallbackError, match="not installed"):
            step(X, TAGS)
        with use_backends("reference", "error"), warnings.catch_warnings():
            warnings.simplefilter("error")
            assert step(X, TAGS).by == ["reference"] * 5
    assert step.plan("cpu", env=Env(native="x")).describe() == "reference   (rust: x)"
    assert len(seen["rust"]) == 0


def test_a_device_without_a_registered_kernel_is_not_a_fallback(monkeypatch):
    _modules(monkeypatch)
    with use_env(Env(native=None)), use_backends(fallback="error"):
        assert _step().plan("mps").describe() == "reference   (no kernel)"
        _step()(X.to("meta"), TAGS)  # meta: no kernel kind at all, so no error


def test_a_kernel_that_does_not_import_or_declines_is_excluded_with_its_reason(monkeypatch):
    _modules(monkeypatch, available=lambda: "protocol 2, need 3")
    p = _step().plan("cpu", env=Env(native=None))
    assert p.kernels == () and p.excluded == (("rust", "protocol 2, need 3"),)
    broken = Step("broken", reference="fake_step_reference:run", backends={"rust": "no_such_module_xyz"})
    p = broken.plan("cpu", env=Env(native=None))
    assert p.excluded[0][0] == "rust" and "does not import" in p.excluded[0][1]


def test_tensor_item_args_are_split_and_merged(monkeypatch):
    _modules(monkeypatch, accepts=lambda x, tags, scale=2.0: Accept.items([bool(v % 2) for v in x.tolist()], "even"))
    with use_env(Env(native=None)), pytest.warns(FallbackWarning):
        out = _step()(X, TAGS, scale=3.0)
    assert torch.equal(out.y, X * 3)
    assert out.by == ["reference", "rust", "reference", "rust", "reference"]


def test_move_is_a_fallback():
    x = torch.ones(3)
    assert steps.move(x, "cpu", step="s", reason="r") is x
    with pytest.warns(FallbackWarning, match="move cpu→meta"):
        y = steps.move([x, (x,)], "meta", step="s", reason="float64 on MPS")
    assert y[0].device.type == "meta" and y[1][0].device.type == "meta"
    assert steps.counters()["fallbacks"][0]["reason"] == "float64 on MPS"
    with use_backends(fallback="error"), pytest.raises(FallbackError):
        steps.move(x, "meta", step="s", reason="r")


def test_since_gives_the_counters_after_a_mark(monkeypatch):
    _modules(monkeypatch)
    step = _step()
    with use_env(Env(native=None)):
        step(X, TAGS)
        mark = steps.counters()
        step(X[:2], TAGS[:2])
    assert steps.since(mark) == dict(calls={"fake/rust": dict(calls=1, items=2, seconds=0.0)}, fallbacks=[])


# -- Ragged --------------------------------------------------------------------------


def test_ragged_runs_take_and_sizes():
    r = Ragged.from_list([torch.ones(2, 3), torch.zeros(0, 3), torch.full((1, 3), 5.0)])
    assert len(r) == 3 and r.sizes == (2, 0, 1)
    assert r.offsets.tolist() == [0, 2, 2, 3]
    assert [t.shape[0] for t in r.runs()] == [2, 0, 1]
    t = r.take([2, 0])
    assert t.sizes == (1, 2) and t.values[0, 0] == 5.0
    d = Ragged(r.values, r.offsets)  # sizes on the device only
    assert d.sizes is None and d.host().sizes == (2, 0, 1)
    with pytest.raises(ValueError):
        Ragged.from_sizes(torch.ones(3, 1), [1, 1])
    empty = Ragged.from_list([], like=torch.ones(0, 3))
    assert len(empty) == 0 and empty.values.shape == (0, 3)


# -- capture, replay, compare ------------------------------------------------------------


def test_capture_saves_every_nth_call(tmp_path):
    from probixi.indexer.forward import detector_to_q

    g = dict(beam_center=(50.0, 60.0), clen=0.1, pixel_size=75e-6, wavelength=1.0)
    _capture.configure(str(tmp_path), steps="lift", every=2)
    for _ in range(3):
        detector_to_q(torch.tensor([[10.0, 20.0]]), g)
    files = sorted((tmp_path / "lift").glob("*.pt"))
    assert len(files) == 2
    rec = torch.load(files[0], weights_only=False)
    assert rec["step"] == "lift" and rec["backend"] in ("reference", "rust")
    out = steps.get("lift").run("reference", *rec["args"], **rec["kwargs"])
    assert torch.equal(out.q, rec["out"].q)
    # on a machine without probixi_native the CPU kernel is refused, never run
    replayed = steps.replay(str(tmp_path), "lift", device="cpu")
    assert all(r["calls"] == 0 or k == "rust" for k, r in replayed.items())


def test_compare_reports_errors_as_fractions_of_the_tolerance():
    from probixi.steps._capture import compare

    ref = Out(torch.tensor([1.0, 2.0, 100.0]), [])
    near = Out(ref.y * (1 + 5e-5), [])
    far = Out(ref.y + torch.tensor([0.0, 0.0, 1.0]), [])
    assert compare(ref, near, {})["y"]["failed"] == 0
    assert 0.3 < compare(ref, near, {})["y"]["max_of_tol"] < 0.33  # 100 * 5e-5 / (1e-2 + 1e-4 * rms)
    assert compare(ref, far, {})["y"]["failed"] == 1
    assert compare(SimpleNamespace(), SimpleNamespace(), {}) == {}
    ints = compare((torch.tensor([1, 2]),), (torch.tensor([1, 3]),), {})
    assert ints["out"] == dict(rule="exact", n=2, failed=1)


# -- the registry and the plan report ---------------------------------------------------


def test_registered_steps_resolve_and_report():
    assert {s.name for s in steps.all_steps()} == set(steps.STEPS)
    text = steps.report("cpu")
    for name in steps.STEPS:
        assert name in text
    with pytest.raises(KeyError):
        steps.get("nope")


def test_check_stops_a_run_when_a_registered_kernel_is_unavailable():
    with use_env(Env(triton="Triton does not import")):
        with pytest.warns(FallbackWarning, match="Triton does not import"):
            steps.check(torch.device("cuda"))
        with use_backends(fallback="error"), pytest.raises(FallbackError):
            steps.check(torch.device("cuda"))
    with use_backends(fallback="error"):
        steps.check(torch.device("mps"))  # no MPS kernel is registered: nothing to miss


def test_cli_backends_report(monkeypatch):
    from click.testing import CliRunner

    from probixi.cli import main

    monkeypatch.delenv("PROBIXI_BACKENDS", raising=False)
    monkeypatch.delenv("PROBIXI_FALLBACK", raising=False)
    res = CliRunner().invoke(main, ["--backends-report", "--device", "cpu"])
    assert res.exit_code == 0, res.output
    assert "refine_orientations" in res.output and "backends on cpu" in res.output
    res = CliRunner().invoke(main, ["--backends", "fast", "--backends-report"])
    assert res.exit_code != 0 and "not one of" in res.output
    res = CliRunner().invoke(main, ["-o", "x.db"])
    assert res.exit_code != 0 and "Missing option '-i'" in res.output


# -- the stream records the step counters ---------------------------------------------------


def test_index_stream_stats_carry_the_step_counters(monkeypatch):
    from probixi import Probixi
    from probixi.indexer import FrameIndexResult, FrameIndexStream, IndexStats
    from probixi.indexer.forward import detector_to_q

    p = object.__new__(Probixi)
    p._frame_scales = {}
    p._calibration_options = {"n_seed": 2}
    p._calibration_boundary = 0
    p.threshold_calibration = SimpleNamespace(threshold=5.0)
    p.cell_calibrate = False
    g = dict(beam_center=(50.0, 60.0), clen=0.1, pixel_size=75e-6, wavelength=1.0)

    def peaks(frames, start_index, update_noise):
        return enumerate(frames, start_index)

    def index(peaks, batch_size, bright_threshold, enrich_alpha):
        def generate():
            for i, _ in peaks:
                detector_to_q(torch.zeros((3, 2)), g)
                yield FrameIndexResult(i, [], torch.empty((0, 2)), torch.empty(0))

        return FrameIndexStream(generate(), IndexStats())

    monkeypatch.setattr(p, "peak_stream", peaks)
    p.indexer = SimpleNamespace(index_frame_stream=index)
    stream = p.index_frame_stream((torch.zeros((1, 1)) for _ in range(4)), batch_size=2)
    assert len(list(stream)) == 4
    calls = stream.stats.steps["calls"]
    lifts = [v for k, v in calls.items() if k.startswith("lift/")]  # reference, or Rust where built
    assert len(lifts) == 1 and lifts[0] == dict(calls=4, items=12, seconds=0.0)


# -- the phase A steps: kernel against reference, on CUDA -------------------------------------


def _geometry_tensors(panels: bool):
    consts = torch.tensor([512.0, 520.0, 75e-6 * 1e10, 0.12 * 1e10, 1.03], device="cuda")
    if not panels:
        return torch.empty((0, 10), device="cuda"), consts
    bases = torch.tensor(
        [
            [0, 511, 0, 1029, -515.0, -520.0, 1.0, 0.0, 0.0, 1.0],
            [512, 1023, 0, 1029, -515.0, 5.0, 1.0, 0.0, 0.0, 1.0],
        ],
        device="cuda",
    )
    return bases, consts


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("panels", [False, True])
def test_lift_and_project_kernels_match_the_reference(panels):
    from probixi.steps._capture import compare

    bases, consts = _geometry_tensors(panels)
    gen = torch.Generator(device="cuda").manual_seed(0)
    pos = torch.rand((5000, 2), device="cuda", generator=gen) * torch.tensor([1024.0, 1030.0], device="cuda")
    lift, project = steps.get("lift"), steps.get("project")
    ref = lift.run("reference", pos, bases, consts)
    out = lift.run("triton", pos, bases, consts)
    assert compare(ref, out, lift.compare)["q"]["failed"] == 0
    back_ref = project.run("reference", ref.q, bases, consts)
    back = project.run("triton", ref.q, bases, consts)
    res = compare(back_ref, back, project.compare)["xy"]
    assert res["failed"] == 0, res
    with use_env(Env()):  # this machine
        assert lift(pos, bases, consts).q.shape == (5000, 3)
    assert "lift/triton" in steps.counters()["calls"]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_refine_orientations_takes_a_batch_only_within_the_cap(monkeypatch):
    import probixi.steps.refine_orientations.triton as kernel_side
    from probixi.indexer.refine import refine_multiframe_known_B

    monkeypatch.setattr(kernel_side, "PEAK_CAP", 128)  # this branch's kernel holds 8192

    gen = torch.Generator(device="cuda").manual_seed(1)
    A = [torch.eye(3, device="cuda") * 0.02 + 1e-3 * torch.randn(3, 3, device="cuda", generator=gen) for _ in range(2)]
    q_small = [torch.randn(40, 3, device="cuda", generator=gen) * 0.1 for _ in range(2)]
    refine_multiframe_known_B([a[None] for a in A], q_small, max_iters=20)
    assert "refine_orientations/triton" in steps.counters()["calls"]
    big = [q_small[0], torch.randn(129, 3, device="cuda", generator=gen) * 0.1]
    with pytest.warns(FallbackWarning, match="more than 128 peaks"):
        refine_multiframe_known_B([a[None] for a in A], big, max_iters=20)
    f = steps.counters()["fallbacks"]
    assert f == [dict(step="refine_orientations", backend="triton", device="cuda",
                      reason="a frame with more than 128 peaks in the batch", items=2)]
    with use_backends(fallback="error"), pytest.raises(FallbackError):
        refine_multiframe_known_B([a[None] for a in A], big, max_iters=20)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_pair_cc_kernel_matches_the_reference():
    from probixi.steps.pair_cc import Params

    gen = torch.Generator(device="cuda").manual_seed(2)
    n, per, C, G = 40, 60, 5, 3
    rows = [torch.unique(torch.randint(0, 300, (per,), device="cuda", generator=gen)) for _ in range(n)]
    sizes = [len(r) for r in rows]
    offsets = torch.tensor([0, *torch.tensor(sizes).cumsum(0).tolist()], device="cuda")
    k = torch.cat(rows)
    v = torch.randn(len(k), device="cuda", generator=gen)
    grp = torch.randint(0, G, (len(k),), device="cuda", generator=gen)
    partners = torch.randint(0, n, (n, C), device="cuda", generator=gen).to(torch.int32)
    s = steps.get("pair_cc")
    args = (offsets, k, v, grp, k, v * 0.5 + 0.1 * torch.randn(len(k), device="cuda", generator=gen), partners, Params(G))
    from probixi.steps._capture import compare

    res = compare(s.run("reference", *args), s.run("triton", *args), s.compare)
    assert res["novl"]["failed"] == 0 and res["cc"]["failed"] == 0, res


# -- the Rust (CPU) kernels: built by bin/wt gpu on merlin, absent on a laptop without Rust --

NATIVE = __import__("probixi.steps._native", fromlist=["why_not"]).why_not() is None


@pytest.mark.skipif(not NATIVE, reason="probixi_native is not built")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("panels", [False, True])
def test_lift_rust_matches_the_reference(dtype, panels):
    from probixi.steps._capture import compare

    consts = torch.tensor([512.0, 520.0, 75e-6 * 1e10, 0.12 * 1e10, 1.03], dtype=dtype)
    bases = (
        torch.tensor([[0, 511, 0, 1029, -515.0, -520.0, 1.0, 0.0, 0.0, 1.0],
                      [512, 1023, 0, 1029, -515.0, 5.0, 1.0, 0.0, 0.0, 1.0]], dtype=dtype)
        if panels else torch.empty((0, 10), dtype=dtype)
    )
    gen = torch.Generator().manual_seed(3)
    pos = (torch.rand((20000, 2), generator=gen, dtype=dtype) * torch.tensor([1100.0, 1100.0], dtype=dtype)) - 30.0
    lift = steps.get("lift")
    res = compare(lift.run("reference", pos, bases, consts), lift.run("rust", pos, bases, consts), lift.compare)
    assert res["q"]["failed"] == 0, res
    with use_env(Env(native=None)):
        lift(pos, bases, consts)
    assert "lift/rust" in steps.counters()["calls"]
