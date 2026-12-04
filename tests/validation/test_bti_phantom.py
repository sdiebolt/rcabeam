"""The fiber-phantom simulator, and orientation recovery on a small phantom."""

import numpy as np
import pytest

from rcabeam.sim import simulate_point
from validation import bti
from validation import bti_compare as compare


@pytest.mark.parametrize("config", ["RC", "CR"])
def test_binned_simulator_matches_simulate_point(config):
    geom = bti.probe(16)
    angles = np.deg2rad([-10.0, 0.0, 12.0])
    rng = np.random.default_rng(4)
    positions = np.column_stack(
        [rng.uniform(-1e-3, 1e-3, 20), rng.uniform(6e-3, 8e-3, 20), rng.uniform(-1e-3, 1e-3, 20)]
    )
    amplitudes = rng.standard_normal(20)
    expected = sum(
        amplitude * simulate_point(geom, angles, (x, z, y), bti.SAMPLES, bti.T_START, config, sigma_t=bti.SIGMA_T)
        for (x, z, y), amplitude in zip(positions.tolist(), amplitudes, strict=True)
    )
    actual = bti.simulate_scatterers(positions, amplitudes, geom, angles, bti.SAMPLES, bti.T_START, config)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-4


def test_fiber_phantom_follows_its_orientation():
    positions, amplitudes = bti.fiber_phantom(35.0, 40e-3, (6e-3, 7e-3), n_fibers=1, rng=np.random.default_rng(0))
    lateral = positions[:, [0, 2]] - positions[:, [0, 2]].mean(axis=0)
    _, vectors = np.linalg.eigh(lateral.T @ lateral)
    assert bti.angle_error(np.rad2deg(np.arctan2(vectors[1, 1], vectors[0, 1])), 35.0) < 2
    assert len(amplitudes) == len(positions) == round(1.5e-3 / (bti.SOUND_SPEED / bti.CENTER_HZ / 4))


def test_estimators_recover_fiber_orientation_and_anisotropy():
    setup = compare.Setup(elements=48, angle_count=16, fibers=600, extent_m=8e-3, subaperture=19, depths_m=(7.5e-3,))
    phantoms = [compare.Scenario(f"fibers {t:g}", "sweep", t, t) for t in (20.0, 110.0)]
    phantoms.append(compare.Scenario("isotropic", "isotropic", None, None))
    rows = [
        row
        for number, phantom in enumerate(phantoms)
        for row in compare.evaluate(phantom, setup, number, references=False)
        if row["method"] in (compare.CROSS, compare.FMAS)
    ]
    fibers = [row for row in rows if row["theta_true_deg"] is not None]
    isotropic = [row for row in rows if row["theta_true_deg"] is None]
    assert all(row["error_deg"] < 15 for row in fibers), fibers
    assert min(row["anisotropy"] for row in fibers) > 3 * max(row["anisotropy"] for row in isotropic)


def test_rejects_an_unknown_configuration():
    with pytest.raises(ValueError, match="config"):
        bti.simulate_scatterers(np.zeros((1, 3)), np.ones(1), bti.probe(4), np.zeros(1), 10, 0.0, "XY")
