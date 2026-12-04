"""The clutter-filter benchmark: arguments, a small GPU run, failure records and memory release."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import clutter


@pytest.mark.parametrize(
    "args",
    [
        ["--repeat", "0"],
        ["--frames", "1"],
        ["--grid", "-1"],
        ["--rank-start", "-1"],
        ["--frames", "8", "--rank-start", "9"],
        ["--rank-stop", "2"],
    ],
)
def test_invalid_arguments_exit_before_running(monkeypatch, args):
    monkeypatch.setattr(clutter, "run", lambda **kwargs: pytest.fail("Ran with invalid arguments"))
    with pytest.raises(SystemExit, match="2"):
        clutter.main(args)


def test_accuracy_is_opt_in(monkeypatch):
    calls = []
    monkeypatch.setattr(clutter, "run", lambda **kwargs: {"filtered": {}})
    monkeypatch.setattr(clutter.clutter_accuracy, "run", lambda **kwargs: calls.append(kwargs) or {})
    assert set(clutter.main([])["suites"]) == {"clutter"}
    report = clutter.main(["--accuracy"])
    assert calls == [{"input_dtype": "complex64"}, {"input_dtype": "complex128"}]
    assert set(report["suites"]["clutter_accuracy"]) == {"complex64", "complex128"}
    assert "gpu" in report["environment"]


@pytest.mark.parametrize("frames", [16, 200])
def test_small_gpu_run(monkeypatch, capsys, frames):
    pytest.importorskip("rcabeam._cuda_impl")
    pytest.importorskip("cupy")
    from benchmarks import clutter_pipeline

    monkeypatch.setattr(clutter, "monitor_gpu", lambda bus: nullcontext([]))
    monkeypatch.setattr(clutter_pipeline, "monitor_gpu", lambda bus: nullcontext([]))
    report = clutter.run(
        grid=3, elements=4, angles=2, frames=frames, repeat=1, rank_start=2, rank_stop=12 if frames == 16 else frames
    )
    assert len(report["filtered"]) == 8
    for case in report["filtered"].values():
        assert "skipped" not in case
        assert len(case["trials"]) == 1
        trial = case["trials"][0]
        assert trial["peak_cupy_bytes"] > 0 and trial["total_ms"] > 0
        assert trial["decomposition_ms"]["matrix_ms"] >= 0
        assert trial["decomposition_ms"]["decomposition_ms"] >= 0
        assert trial["stages_ms"]["clutter_ms"] >= 0
        assert "pd_error_vs_svd128" in case
        assert 0 <= case["component_retention"]["blood_power_fraction"] <= 1 + 1e-5
        if frames == 200 and trial["gram_diagnostics"]:
            assert trial["projector_modes"] == 2
    assert report["component_additivity_relative_error"] < 5e-4
    assert report["diagnostics"]["mixture"]["modes_above_0.001_peak"] > 1
    assert report["timings"][0]["total_ms"] > 0
    assert report["timings"][0]["raw_h2d_ms"] > 0
    text = capsys.readouterr().out
    assert "GPU filters" in text and "Validation passed" in text
    assert '"singular_values"' not in text and '"telemetry_' not in text


def _compare(monkeypatch, run, repeat):
    pytest.importorskip("cupy")
    from benchmarks import clutter_pipeline

    monkeypatch.setattr(clutter_pipeline, "monitor_gpu", lambda bus: nullcontext([]))
    monkeypatch.setattr(clutter_pipeline, "filtered_opw", run)
    scene = SimpleNamespace(grid=(np.array([0]),) * 3)
    sampled = {name: np.ones((1, 1, 1, 4), complex) for name in ("mixture", "tissue", "blood", "noise")}
    return clutter_pipeline.compare_filters(
        None, scene, sampled, scene.grid, rank_start=1, rank_stop=4, repeat=repeat, bus="test"
    )


def _fake_result(value):
    return {
        "power": np.full((1, 1, 1), value),
        "basis": np.eye(4, dtype=complex),
        "singular_values": [1.0] * 4,
        "total_ms": 1,
        "stages_ms": {"clutter_ms": 0.5},
        "gram_diagnostics": {},
    }


def test_memory_skip_without_fallback(monkeypatch):
    cp = pytest.importorskip("cupy")
    calls = []

    def run(raw, scene, *, domain, variant, rank_start, rank_stop, interpolation):
        calls.append((domain, variant))
        if variant == "svd128":
            raise cp.cuda.memory.OutOfMemoryError(1, 1)
        return _fake_result(0.75)

    result = _compare(monkeypatch, run, repeat=2)
    for domain in ("channel", "beamformed"):
        assert "GPU memory" in result[f"{domain}/svd128"]["skipped"]
        for variant in ("svd64", "gram128", "gram64"):
            assert len(result[f"{domain}/{variant}"]["trials"]) == 2
            assert "pd_error_vs_svd128" not in result[f"{domain}/{variant}"]
            assert calls.count((domain, variant)) == 3
        assert calls.count((domain, "svd128")) == 1


@pytest.mark.parametrize("variant64", ["svd64", "gram64"])
@pytest.mark.parametrize("outcome", ["inaccurate", "numerical"])
def test_complex64_precision_loss_is_reported_without_fallback(monkeypatch, outcome, variant64):
    calls = []

    def run(raw, scene, *, domain, variant, rank_start, rank_stop, interpolation):
        calls.append(variant)
        if variant == variant64 and outcome == "numerical":
            raise np.linalg.LinAlgError("Numerical decomposition failure")
        return _fake_result(1.5 if variant == variant64 else 0.75)

    result = _compare(monkeypatch, run, repeat=1)
    for domain in ("channel", "beamformed"):
        case = result[f"{domain}/{variant64}"]
        if outcome == "numerical":
            assert "decomposition" in case["failed"]
        else:
            assert case["precision_warning"]
            assert case["pd_error_vs_svd128"]["relative_l2"] == 1
    assert calls.count(variant64) == (2 if outcome == "numerical" else 4)


@pytest.mark.cuda_extension
def test_failed_pipeline_releases_its_private_pool(monkeypatch):
    cp = pytest.importorskip("cupy")
    pytest.importorskip("rcabeam._cuda_impl")
    from benchmarks import clutter_pipeline

    def allocate_then_fail(pool, *args, **kwargs):
        with cp.cuda.using_allocator(lambda size: pool.malloc(size)):
            held = cp.ones(2**26, cp.float32)  # 256 MiB, still referenced by this frame's traceback.
            raise cp.cuda.memory.OutOfMemoryError(held.nbytes, 0)

    monkeypatch.setattr(clutter_pipeline, "_filtered_opw", allocate_then_fail)
    cp.cuda.Stream.null.synchronize()
    before = cp.cuda.runtime.memGetInfo()[0]
    for _ in range(3):
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            clutter_pipeline.filtered_opw()
    # Without the release, each failure would keep 256 MiB, so three would keep 768 MiB.
    assert before - cp.cuda.runtime.memGetInfo()[0] < 128 * 2**20
