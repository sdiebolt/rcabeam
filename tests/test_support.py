"""The scene, GPU monitor and volume checks shared by the benchmarks, validation and examples."""

import importlib

import numpy as np
import pytest


def test_shared_scene_preserves_samples_and_phase():
    from support import probe
    from support.scene import ensemble_scene, simulate_channels

    raw, angles, grid, geom = ensemble_scene(3, 4, 2, 3)
    channels = simulate_channels(geom, angles, probe.sample_count(), probe.T_START_S, probe.BANDWIDTH_HZ)
    for data, base in zip(raw, channels, strict=True):
        assert data.shape == (probe.sample_count(), 4, 2, 3)
        np.testing.assert_array_equal(data[..., 0], base)
        np.testing.assert_allclose(data[..., 1], base * np.complex64(np.exp(2j * np.pi / 3)))
    assert tuple(len(v) for v in grid) == (3, 157, 3)


def test_gpu_monitor_allows_other_apps_and_detects_monitor_failure(monkeypatch):
    monitor = importlib.import_module("support.gpu_monitor")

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


@pytest.mark.parametrize("volume", [np.zeros((2, 2)), np.full((2, 2, 2), np.nan)])
def test_invalid_volumes_abort(volume):
    from support.scene import check_volume

    with pytest.raises(ValueError, match="finite canonical"):
        check_volume(volume, (2, 2, 2))
