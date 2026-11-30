"""One lazy entrypoint routes existing suites without duplicating benchmark work."""

import importlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("benchmark")


@pytest.fixture
def runners(entry, monkeypatch):
    calls = []
    for name in (
        "rca_benchmark",
        "clutter_benchmark",
        "two_stage_clutter",
        "clutter_accuracy",
        "approximation_benchmark",
    ):

        def run(*args, _name=name, **kwargs):
            calls.append((_name, args, kwargs))
            return {"module": _name, "args": list(args), "kwargs": kwargs}

        monkeypatch.setitem(sys.modules, f"_support.{name}", SimpleNamespace(main=run, run=run))
    return calls


def test_no_arguments_run_all_suites(entry, runners):
    report = entry.main([])
    assert tuple(report["suites"]) == entry.SUITES
    assert runners[0] == (
        "rca_benchmark",
        (),
        dict(grid=80, elements=80, angles=16, frames=200, repeat=3, interpolation="linear", sampling_mode="BS100BW"),
    )
    assert all(kw["rank_start"] == 40 and kw["rank_stop"] == 200 for _, _, kw in runners[1:])
    assert runners[-1][2]["frame_chunk"] == 128


def test_default_rank_scales_with_frame_count(entry, runners):
    entry.main(["--frames", "17"])
    assert runners[-1][2]["rank_start"] == 3


def test_all_routes_shared_settings_and_writes_one_report(entry, runners, tmp_path, capsys):
    path = tmp_path / "benchmark.json"
    report = entry.main(
        [
            "--grid",
            "3",
            "--elements",
            "4",
            "--angles",
            "2",
            "--frames",
            "7",
            "--repeat",
            "1",
            "--rank-start",
            "2",
            "--rank-stop",
            "6",
            "--density",
            "8",
            "16",
            "--frame-chunk",
            "3",
            "--dmas-frame-chunk",
            "128",
            "--output",
            str(path),
        ]
    )
    common = dict(grid=3, elements=4, angles=2, frames=7, repeat=1, sampling_mode="BS100BW")
    filtered = dict(**common, rank_start=2, rank_stop=6)
    assert runners == [
        ("rca_benchmark", (), dict(common, interpolation="linear")),
        ("two_stage_clutter", (), dict(**filtered, density=[8, 16], frame_chunk=3)),
        ("approximation_benchmark", (), dict(**filtered, family="xdoppler-rc-fmas", interpolation="linear")),
        ("approximation_benchmark", (), dict(**filtered, family="st-sw", interpolation="linear")),
        ("approximation_benchmark", (), dict(**filtered, family="dmas", frame_chunk=128, interpolation="linear")),
    ]
    assert json.loads(path.read_text()) == report
    assert report["targets"]["complete_pipeline_ms"] == report["targets"]["reconstruction_only_ms"] == 400
    assert '"suites"' not in capsys.readouterr().out


def test_extended_precision_is_opt_in_and_has_separate_fixture(entry, runners):
    report = importlib.import_module("benchmark_clutter").main(["--extended-clutter"])
    assert runners[0][0] == "clutter_benchmark"
    assert runners[-2:] == [
        ("clutter_accuracy", (), {"input_dtype": "complex64"}),
        ("clutter_accuracy", (), {"input_dtype": "complex128"}),
    ]
    assert set(report["suites"]["clutter_accuracy"]) == {"complex64", "complex128"}


@pytest.mark.parametrize(
    "args",
    [
        ["--suite", "all"],
        ["--grid", "0"],
        ["--frames", "1"],
        ["--angles", "1"],
        ["--repeat", "0"],
        ["--rank-start", "-1"],
        ["--rank-stop", "2"],
        ["--rank-start", "201"],
        ["--frame-chunk", "0"],
        ["--dmas-frame-chunk", "0"],
        ["--density", "nan"],
        ["--density", "1"],
        ["--density", "8", "8"],
    ],
)
def test_invalid_arguments_before_optional_imports(entry, monkeypatch, args):
    monkeypatch.setattr(entry.importlib, "import_module", lambda name: pytest.fail(f"Unexpected import {name}"))
    with pytest.raises(SystemExit, match="2"):
        entry.main(args)


def test_help_before_optional_imports(entry, monkeypatch, capsys):
    monkeypatch.setattr(entry.importlib, "import_module", lambda name: pytest.fail(f"Unexpected import {name}"))
    with pytest.raises(SystemExit, match="0"):
        entry.main(["--help"])
    text = capsys.readouterr().out
    assert "--suite" not in text and "--extended-clutter" not in text and "two-stage" in text


def test_strict_report_rejects_nonfinite_details(entry, runners, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "_support.rca_benchmark", SimpleNamespace(main=lambda **kw: {"bad": float("nan")}))
    path = tmp_path / "report.json"
    with pytest.raises(ValueError):
        entry.main(["--output", str(path)])
    assert not path.exists()


def test_real_gpu_all_suites(entry, monkeypatch, tmp_path):
    pytest.importorskip("cupy")
    pytest.importorskip("rcabeam._cuda_impl")
    reconstruction = importlib.import_module("_support.rca_benchmark")
    clutter = importlib.import_module("_support.clutter_benchmark")
    pipeline = importlib.import_module("_support.two_stage_clutter")
    filters = importlib.import_module("_support.clutter_pipeline")
    approximation = importlib.import_module("_support.approximation_benchmark")
    for module in (reconstruction, clutter, pipeline, filters, approximation):
        monkeypatch.setattr(module, "monitor_gpu", lambda bus: nullcontext([]))
    monkeypatch.setattr(reconstruction, "_matrix_reference", lambda *args: None)
    path = tmp_path / "all.json"
    import rcabeam.gpu_clutter as gpu_clutter

    with (
        patch.object(gpu_clutter, "_direct_svd", wraps=gpu_clutter._direct_svd) as solver,
        patch.object(gpu_clutter.cp.linalg, "eigh", side_effect=AssertionError("Unexpected Gram/EVD")),
    ):
        report = entry.main(
            [
                "--grid",
                "3",
                "--elements",
                "4",
                "--angles",
                "2",
                "--frames",
                "7",
                "--repeat",
                "1",
                "--rank-start",
                "2",
                "--density",
                "8",
                "--frame-chunk",
                "3",
                "--dmas-frame-chunk",
                "4",
                "--output",
                str(path),
            ]
        )
    assert solver.call_count > 0
    assert all(call.kwargs["precision"] == "complex64" for call in solver.call_args_list)
    assert json.loads(path.read_text()) == report
    assert set(report["suites"]) == set(entry.SUITES)
    reconstructed = report["suites"]["reconstruction"]
    assert reconstructed["channel_shape"] == [276, 4, 2, 7]
    assert all(len(trials) == 1 for trials in reconstructed["trials"].values())
    assert all(suite["filter"] == "svd64" for name, suite in report["suites"].items() if name != "reconstruction")
    comparison = importlib.import_module("benchmark_clutter").main(
        ["--grid", "3", "--elements", "4", "--angles", "2", "--frames", "7", "--repeat", "1"]
    )
    assert len(comparison["suites"]["clutter"]["filtered"]) == 8
    assert report["suites"]["pipeline"]["results"]["cases"]["two_stage/8"]["trials"]
    assert report["suites"]["dmas"]["frame_chunk"] == 4
    for method in ("xdoppler", "rc_fmas"):
        timings = report["suites"]["xdoppler-rc-fmas"]["methods"][method]["trials_ms"]
        assert len(timings) == 1 and timings[0] > 0
