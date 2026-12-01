"""The example entry points route lazily and keep GPU trials monitored."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))


@pytest.mark.parametrize("args", [["two-stage"], ["--method", "opw"], ["--no-matrix"]])
def test_benchmark_rejects_selection_arguments(examples, args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("benchmark").main(args)


@pytest.mark.parametrize("headless", [False, True])
def test_visualize_runs_all_methods_without_selection(examples, monkeypatch, headless):
    entry = importlib.import_module("visualize")
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return "volumes", "grid"

    monkeypatch.setitem(sys.modules, "_support.rca_visualization", SimpleNamespace(main=run))
    assert entry.main(["--headless"] if headless else []) == ("volumes", "grid")
    assert calls == [{"show": not headless, "scene": "targets", "view": "all", "save": None}]


@pytest.mark.parametrize("args", [["rca"], ["two-stage"], ["interpolation"], ["--fast"]])
def test_visualize_rejects_selection_arguments(examples, args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("visualize").main(args)


@pytest.mark.parametrize("name", ["benchmark", "visualize"])
def test_entrypoint_help_and_invalid_selection(examples, monkeypatch, capsys, name):
    entry = importlib.import_module(name)

    def reject_import(name):
        raise AssertionError(f"Top-level help must not import optional suite {name}")

    module = "_support.rca_visualization" if name == "visualize" else "_support.opw_pipeline"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(main=reject_import))
    with pytest.raises(SystemExit, match="0"):
        entry.main(["--help"])
    assert ("napari" if name == "visualize" else "SVD channel") in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        entry.main(["missing"])


def test_shared_scene_preserves_samples_and_phase(examples):
    from _support import probe
    from _support.scene import ensemble_scene, simulate_channels

    raw, angles, grid, geom = ensemble_scene(3, 4, 2, 3)
    channels = simulate_channels(geom, angles, probe.sample_count(), probe.T_START_S, probe.BANDWIDTH_HZ)
    for data, base in zip(raw, channels, strict=True):
        assert data.shape == (probe.sample_count(), 4, 2, 3)
        np.testing.assert_array_equal(data[..., 0], base)
        np.testing.assert_allclose(data[..., 1], base * np.complex64(np.exp(2j * np.pi / 3)))
    assert tuple(len(v) for v in grid) == (3, 157, 3)


def test_gpu_monitor_allows_other_apps_and_detects_monitor_failure(examples, monkeypatch):
    from _support import gpu_monitor as monitor

    state = {"failure": False, "terminated": False}

    def reject_worker_query(*args, **kwargs):
        pytest.fail("Other GPU applications must not be queried or rejected")

    monkeypatch.setattr(monitor.subprocess, "check_output", reject_worker_query)

    class Process:
        def __init__(self, command, stdout, **kwargs):
            assert not any("query-compute-apps" in arg for arg in command)
            stdout.write(b"1800, 70, 60, 100\n")
            stdout.flush()

        def poll(self):
            return 1 if state["failure"] else None

        def terminate(self):
            state["terminated"] = True

        def communicate(self):
            return b"", b"query failed" if state["failure"] else b""

    monkeypatch.setattr(monitor.subprocess, "Popen", Process)
    with monitor.monitor_gpu("bus") as samples:
        pass
    assert samples == [[1800, 70, 60, 100]]
    assert state["terminated"]

    state["terminated"] = False
    with pytest.raises(ValueError, match="trial failed"), monitor.monitor_gpu("bus"):
        raise ValueError("trial failed")
    assert state["terminated"]

    state["failure"] = True
    with pytest.raises(RuntimeError, match="monitor errors"), monitor.monitor_gpu("bus"):
        pass


@pytest.mark.parametrize(
    "args", [["--grid", "0"], ["--frequency", "nan"], ["--matrix", "--matrix-side", "0"], ["--angles", "1"]]
)
def test_visualization_invalid_configuration(examples, args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("visualize").main(args)


def test_example_scripts():
    root = Path(__file__).resolve().parents[1] / "examples"
    assert {p.name for p in root.glob("*.py")} == {
        "benchmark_clutter.py",
        "benchmark_interpolation.py",
        "benchmark.py",
        "visualize.py",
        "spinning_ball.py",
        "storage_estimate.py",
    }


@pytest.mark.parametrize("volume", [np.zeros((2, 2)), np.full((2, 2, 2), np.nan)])
def test_invalid_volumes_abort(examples, volume):
    from _support.scene import check_volume

    with pytest.raises(ValueError, match="finite canonical"):
        check_volume(volume, (2, 2, 2))
