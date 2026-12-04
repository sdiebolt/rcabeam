"""The timing benchmark validates arguments before importing the GPU suites and writes one report."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from benchmarks import timing


@pytest.fixture
def calls(monkeypatch):
    """Replace the GPU suites with a recorder."""
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return {"family": kwargs["family"]}

    monkeypatch.setitem(sys.modules, "benchmarks.families", SimpleNamespace(run=run))
    return calls


@pytest.fixture
def no_suites(monkeypatch):
    """Make importing the GPU suites fail."""
    monkeypatch.setitem(sys.modules, "benchmarks.families", None)


def test_defaults_run_all_suites(calls):
    report = timing.main([])
    assert tuple(report["suites"]) == timing.SUITES
    assert [kw["family"] for kw in calls] == list(timing.SUITES)
    assert all(kw["rank_start"] == 40 and kw["rank_stop"] == 200 and kw["frame_chunk"] == 128 for kw in calls)


def test_default_rank_scales_with_frame_count(calls):
    timing.main(["--frames", "17"])
    assert calls[-1]["rank_start"] == 3


def test_settings_are_routed_and_one_report_written(calls, tmp_path, capsys):
    path = tmp_path / "benchmark.json"
    args = "--grid 3 --elements 4 --angles 2 --frames 7 --repeat 1 --rank-start 2 --rank-stop 6 --dmas-frame-chunk 9"
    report = timing.main([*args.split(), "--output", str(path)])
    expected = dict(
        grid=3,
        elements=4,
        angles=2,
        frames=7,
        repeat=1,
        rank_start=2,
        rank_stop=6,
        sampling_mode="BS100BW",
        interpolation="linear",
        frame_chunk=9,
    )
    assert calls == [dict(expected, family=family) for family in timing.SUITES]
    assert json.loads(path.read_text()) == report
    assert report["targets"] == timing.TARGETS
    assert '"suites"' not in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["--grid", "0"],
        ["--frames", "1"],
        ["--angles", "1"],
        ["--repeat", "0"],
        ["--rank-start", "-1"],
        ["--rank-stop", "2"],
        ["--rank-start", "201"],
        ["--dmas-frame-chunk", "0"],
        ["missing"],
    ],
)
def test_invalid_arguments_exit_before_importing_the_suites(no_suites, args):
    with pytest.raises(SystemExit, match="2"):
        timing.main(args)


def test_help_does_not_import_the_suites(no_suites, capsys):
    with pytest.raises(SystemExit, match="0"):
        timing.main(["--help"])
    assert "SVD channel" in capsys.readouterr().out


def test_strict_report_rejects_nonfinite_details(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "benchmarks.families", SimpleNamespace(run=lambda **kw: {"bad": float("nan")}))
    path = tmp_path / "report.json"
    with pytest.raises(ValueError):
        timing.main(["--output", str(path)])
    assert not path.exists()


def test_real_gpu_all_suites(monkeypatch, tmp_path):
    pytest.importorskip("cupy")
    pytest.importorskip("rcabeam._cuda_impl")
    from benchmarks import clutter_pipeline, families
    from rcabeam import gpu_clutter

    for module in (clutter_pipeline, families):
        monkeypatch.setattr(module, "monitor_gpu", lambda bus: nullcontext([]))
    path = tmp_path / "all.json"
    args = "--grid 3 --elements 4 --angles 2 --frames 7 --repeat 1 --rank-start 2 --dmas-frame-chunk 4"
    with (
        patch.object(gpu_clutter, "_direct_svd", wraps=gpu_clutter._direct_svd) as solver,
        patch.object(gpu_clutter.cp.linalg, "eigh", side_effect=AssertionError("Unexpected Gram/EVD")),
    ):
        report = timing.main([*args.split(), "--output", str(path)])
    assert solver.call_count > 0
    assert all(call.kwargs["precision"] == "complex64" for call in solver.call_args_list)
    assert json.loads(path.read_text()) == report
    suites = report["suites"]
    assert set(suites) == set(timing.SUITES)
    assert suites["pipeline"]["channel_shape"] == [276, 4, 2, 7]
    assert len(suites["pipeline"]["trials"]) == 1
    assert all(suite["filter"] == "svd64" for suite in suites.values())
    assert suites["dmas"]["frame_chunk"] == 4
    assert [row["method"] for row in report["rows"]] == [
        "OPW",
        "XDoppler",
        "RC-FMAS",
        "St-SW",
        "DMAS-CCF-ACF",
        "DMAS hybrid",
    ]
    for method in ("xdoppler", "rc_fmas"):
        timings = suites["xdoppler-rc-fmas"]["methods"][method]["trials_ms"]
        assert len(timings) == 1 and timings[0] > 0


def test_pipeline_beamforms_with_the_requested_interpolation(monkeypatch):
    pytest.importorskip("cupy")
    pytest.importorskip("rcabeam._cuda_impl")
    from benchmarks import clutter_pipeline, families

    monkeypatch.setattr(clutter_pipeline, "monitor_gpu", lambda bus: nullcontext([]))
    with patch.object(clutter_pipeline, "OpwWorkspace", wraps=clutter_pipeline.OpwWorkspace) as workspace:
        suite = families.run(
            family="pipeline",
            grid=3,
            elements=4,
            angles=2,
            frames=7,
            repeat=1,
            rank_start=2,
            rank_stop=None,
            sampling_mode="BS100BW",
            interpolation="cubic",
            frame_chunk=4,
        )
    assert suite["interpolation"] == "cubic"
    assert {call.kwargs["interpolation"] for call in workspace.call_args_list} == {"cubic"}
