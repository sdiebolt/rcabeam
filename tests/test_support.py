"""The scene, GPU monitor and volume checks shared by the benchmarks, validation and examples."""

import numpy as np
import pytest

from support import gpu_monitor, probe
from support.scene import TARGETS, check_volume, ensemble_scene, simulate_channels, target_voxels


def test_shared_scene_preserves_samples_and_phase():
    raw, angles, grid, geom = ensemble_scene(3, 4, 2, 3)
    channels = simulate_channels(geom, angles, probe.sample_count(), probe.T_START_S, probe.BANDWIDTH_HZ)
    for data, base in zip(raw, channels, strict=True):
        assert data.shape == (probe.sample_count(), 4, 2, 3)
        np.testing.assert_array_equal(data[..., 0], base)
        np.testing.assert_allclose(data[..., 1], base * np.complex64(np.exp(2j * np.pi / 3)))
    assert tuple(len(v) for v in grid) == (3, 157, 3)
    for voxel, (point, _) in zip(target_voxels(grid), TARGETS, strict=True):
        for axis, index, position in zip(grid, voxel, point, strict=True):
            assert abs(axis[index] - position) == np.min(abs(axis - position))


@pytest.fixture
def nvidia_smi(monkeypatch):
    """Fake nvidia-smi process whose output and failure are set by the test."""
    state = {"output": b"1800, 70, 60, 100\n", "failure": False, "terminated": False}

    class Process:
        def __init__(self, command, stdout, **kwargs):
            stdout.write(state["output"])
            stdout.flush()

        def poll(self):
            return 1 if state["failure"] else None

        def terminate(self):
            state["terminated"] = True

        def communicate(self):
            return b"", b"query failed" if state["failure"] else b""

    monkeypatch.setattr(gpu_monitor.subprocess, "Popen", Process)
    return state


def test_gpu_monitor_collects_samples(nvidia_smi):
    nvidia_smi["output"] = b"1800, 70, 60, 100\n1700, [N/A], 61, 90\n[Not Supported], 1, 2, 3\n1600, 80, 62, 95\n"
    with gpu_monitor.monitor_gpu("bus") as samples:
        pass
    assert samples == [[1800, 70, 60, 100], [1600, 80, 62, 95]]
    assert nvidia_smi["terminated"]


def test_gpu_monitor_failure_does_not_hide_the_block_error(nvidia_smi):
    with pytest.raises(ValueError, match="trial failed"), gpu_monitor.monitor_gpu("bus"):
        raise ValueError("trial failed")
    assert nvidia_smi["terminated"]
    nvidia_smi["failure"] = True
    with pytest.raises(ValueError, match="trial failed"), gpu_monitor.monitor_gpu("bus"):
        raise ValueError("trial failed")
    with pytest.raises(RuntimeError, match="query failed"), gpu_monitor.monitor_gpu("bus"):
        pass


@pytest.mark.parametrize("volume", [np.zeros((2, 2)), np.full((2, 2, 2), np.nan)])
def test_invalid_volumes_abort(volume):
    with pytest.raises(ValueError, match="finite canonical"):
        check_volume(volume, (2, 2, 2))
