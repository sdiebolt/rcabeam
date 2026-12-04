"""The clutter scene is reproducible and its components add up to the mixture."""

import numpy as np
import pytest

from rcabeam.sim import delay_rca_channels, simulate_point
from support import probe
from support.clutter_scene import ClutterScene, clutter_scene
from support.scene import TARGETS


def test_components_reproduce_mixture_and_temporal_structure():
    scene = clutter_scene(3, 4, 3, 32)
    mixture = scene.channels()
    tissue, blood, noise = [scene.channels(name) for name in ("tissue", "blood", "noise")]
    for config in range(2):
        actual = mixture[config]
        assert actual.shape == (probe.sample_count(), 4, 3, 32)
        assert actual.dtype == np.complex64 and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, scene.channels()[config])
        np.testing.assert_allclose(actual, tissue[config] + blood[config] + noise[config], rtol=2e-5, atol=2e-5)
        assert np.isfinite(actual).all()
    assert not np.array_equal(noise[0], noise[1])
    np.testing.assert_allclose(noise[0].real.std(), scene.noise_std, rtol=0.02)
    np.testing.assert_allclose(noise[0].imag.std(), scene.noise_std, rtol=0.02)
    tissue_weights, blood_weights = scene.temporal[: scene.tissue_count], scene.temporal[scene.tissue_count :]
    assert len(blood_weights) == len(TARGETS)
    assert np.linalg.matrix_rank(tissue_weights) > 1
    assert np.linalg.matrix_rank(blood_weights) == 5
    assert np.linalg.norm(tissue_weights.conj() @ blood_weights.T) > 0  # Not orthogonal by construction.
    assert np.linalg.norm(tissue_weights) > 10 * np.linalg.norm(blood_weights)
    with pytest.raises(ValueError, match="component"):
        scene.channels("missing")


def test_shared_rc_cr_model_and_independent_numpy_das():
    scene = clutter_scene(3, 3, 2, 8)
    raw = scene.channels("blood")
    x, z, y = TARGETS[0][0]
    axes = (np.array([x]), np.array([z]), np.array([y]))
    for config, (data, spatial) in enumerate(zip(raw, scene.spatial, strict=True)):
        label = ("RC", "CR")[config]
        target = scene.tissue_count
        independent = simulate_point(
            scene.geom,
            scene.angles,
            tuple(scene.points[target]),
            probe.sample_count(),
            probe.T_START_S,
            label,
            bandwidth_hz=probe.BANDWIDTH_HZ,
        )
        np.testing.assert_array_equal(spatial[..., target], independent)
        for frame in (0, 3, 7):
            actual = delay_rca_channels(
                data[..., frame], scene.angles, probe.T_START_S, axes, scene.geom, label, use_cuda=False
            )
            expected = sum(
                delay_rca_channels(
                    spatial[..., point], scene.angles, probe.T_START_S, axes, scene.geom, label, use_cuda=False
                )
                * scene.temporal[point, frame]
                for point in range(target, len(scene.points))
            )
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("kwargs", [{"frames": 1}, {"frames": 2.5}, {"elements": 0}, {"seed": -1}, {"grid_size": True}])
def test_invalid_scene_dimensions(kwargs):
    with pytest.raises(ValueError):
        clutter_scene(**kwargs)


def test_scene_seed_changes_input_not_geometry():
    a = clutter_scene(2, 2, 1, 8, seed=42)
    b = clutter_scene(2, 2, 1, 8, seed=43)
    assert not np.array_equal(a.points, b.points)
    assert not np.array_equal(a.temporal, b.temporal)
    np.testing.assert_array_equal(a.angles, b.angles)
    for x, y in zip(a.grid, b.grid, strict=True):
        np.testing.assert_array_equal(x, y)


def test_blood_statistics_and_slow_tissue_modulation(monkeypatch):
    # Changed class constants must reach the builder, so the reported values are the ones used.
    monkeypatch.setattr(ClutterScene, "prf_hz", 1000.0)
    monkeypatch.setattr(ClutterScene, "blood_correlation", 0.8)
    monkeypatch.setattr(ClutterScene, "tissue_amplitude", 10.0)
    scene = clutter_scene(2, 1, 1, 2048)
    time = np.arange(2048) / scene.prf_hz
    weights = scene.temporal[scene.tissue_count :] * np.exp(-2j * np.pi * np.linspace(35, 140, 5)[:, None] * time)
    estimated = np.sum(weights[:, 1:] * weights[:, :-1].conj()) / np.sum(np.abs(weights[:, :-1]) ** 2)
    np.testing.assert_allclose(estimated, scene.blood_correlation, atol=0.025)
    tissue = scene.temporal[: scene.tissue_count]
    assert np.max(np.abs(tissue[:, 1:] - tissue[:, :-1])) < 0.6
    assert scene.tissue_amplitude * 0.9 < np.max(np.abs(tissue)) <= scene.tissue_amplitude * 1.051
