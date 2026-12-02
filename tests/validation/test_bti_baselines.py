"""The published RCA-BTI alternatives and the comparison harness of validation.bti_compare."""

import numpy as np
import pytest

from rcabeam.bti import compound_channels, kernel_grid
from validation import bti
from validation import bti_baselines as base
from validation import bti_compare as compare

ANGLES = np.deg2rad([-10.0, 0.0, 12.0])


def _scatterers(count=12, seed=4):
    rng = np.random.default_rng(seed)
    positions = np.column_stack(
        [rng.uniform(-1e-3, 1e-3, count), rng.uniform(6e-3, 8e-3, count), rng.uniform(-1e-3, 1e-3, count)]
    )
    return positions, rng.standard_normal(count)


def _exact(transmit, receive, weights, geom):
    """Echo-by-echo rendering of the same first-order model, the reference for the binned simulator."""
    t = bti.T_START + np.arange(bti.SAMPLES) / geom.fs
    out = np.zeros((bti.SAMPLES, receive.shape[0], transmit.shape[0]), np.complex128)
    for m, delay in enumerate(transmit):
        tau = delay[None, :] + receive
        envelope = np.exp(-(((t[:, None, None] - tau[None]) / bti.SIGMA_T) ** 2))
        out[:, :, m] = np.sum(weights * envelope * np.exp(-2j * np.pi * geom.f_demod * tau)[None], axis=-1)
    return out


@pytest.mark.parametrize("config", ["RR", "CC"])
def test_same_aperture_configurations_match_exact_rendering(config):
    geom = bti.probe(12)
    positions, amplitudes = _scatterers()
    x, z, y = positions.T
    steer, lateral = (y, y) if config == "RR" else (x, x)
    elements = np.asarray(geom.y_el if config == "RR" else geom.x_el)
    transmit = np.stack([z * np.cos(a) + steer * np.sin(a) for a in ANGLES]) / geom.c
    receive = np.sqrt(z[None] ** 2 + (lateral[None] - elements[:, None]) ** 2) / geom.c
    expected = _exact(transmit, receive, amplitudes, geom)
    actual = bti.simulate_scatterers(positions, amplitudes, geom, ANGLES, bti.SAMPLES, bti.T_START, config)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-4


def test_linear_probe_matches_exact_rendering():
    geom = bti.probe(12)
    positions, amplitudes = _scatterers()
    x, z, y = positions.T
    elements = np.asarray(geom.x_el)
    transmit = np.stack([z * np.cos(a) + x * np.sin(a) for a in ANGLES]) / geom.c
    receive = np.sqrt(z[None] ** 2 + (x[None] - elements[:, None]) ** 2 + y[None] ** 2) / geom.c
    weights = amplitudes * np.exp(-4 * np.log(2) * y**2 / 1e-3**2)
    expected = _exact(transmit, receive, weights, geom)
    actual = bti.simulate_linear(positions, amplitudes, elements, ANGLES, bti.SAMPLES, bti.T_START, geom)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-4


def test_cc_equals_rr_rotated_by_90_degrees():
    geom = bti.probe(10)
    positions, amplitudes = _scatterers()
    cc = bti.simulate_scatterers(base.rotate_xy(positions, 25.0), amplitudes, geom, ANGLES, 200, bti.T_START, "CC")
    rr = bti.simulate_scatterers(base.rotate_xy(positions, -65.0), amplitudes, geom, ANGLES, 200, bti.T_START, "RR")
    np.testing.assert_allclose(cc, rr, rtol=1e-4, atol=1e-5 * np.abs(rr).max())


def test_rotate_xy_points_the_probe_x_axis_along_psi():
    point = np.array([[np.cos(np.deg2rad(30)), 5.0, np.sin(np.deg2rad(30))]])
    np.testing.assert_allclose(base.rotate_xy(point, 30.0), [[1.0, 5.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("config", ["RC", "CR"])
def test_per_angle_delays_sum_to_rcabeam_compounding(config):
    geom = bti.probe(16)
    positions, amplitudes = _scatterers(30)
    data = bti.simulate_scatterers(positions, amplitudes, geom, ANGLES, bti.SAMPLES, bti.T_START, config)
    index = np.arange(5, 9)
    depths = 7e-3 + np.arange(-3, 4) * geom.c / (2 * geom.fs)
    grid = kernel_grid(geom, index, index, depths)
    expected = compound_channels(data, ANGLES, bti.T_START, grid, geom, config, method="cross", use_cuda=False)
    gx, gz, gy = (axis.ravel() for axis in np.meshgrid(*grid, indexing="ij"))
    transmit, receive, element_set = bti.config_axes(config)
    points = np.column_stack([gx, gz, gy])
    delayed = base.delay_per_angle(
        data, ANGLES, bti.T_START, points[:, transmit], points[:, receive], gz, getattr(geom, element_set), geom
    )
    actual = delayed.sum(axis=-1).reshape(expected.shape)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5


def test_vector_sum_reproduces_the_numbers_of_their_figure():
    # Chen & Li, Fig. 2: RC axis 86.92 deg, CR axis 65.50 deg -> 67.45 deg, reported as 90 - 67.45 = 22.54 deg.
    combined = base.vector_sum(86.92, 65.50, "transmit")
    assert combined == pytest.approx(67.45, abs=0.01)
    assert base.vector_sum(86.92, 65.50, "receive") != pytest.approx(combined, abs=1)


def test_subplane_wave_groups_and_virtual_positions():
    data = np.arange(2 * 7, dtype=np.complex128).reshape(2, 7)
    grouped = base.subplane_wave_compounding(data, 3)
    np.testing.assert_array_equal(grouped, [[0 + 1 + 2, 3 + 4, 5 + 6], [7 + 8 + 9, 10 + 11, 12 + 13]])
    angles = np.deg2rad(np.linspace(-15, 15, 7))
    positions = base.virtual_positions(angles, 8e-3, 3)
    expected = [-8e-3 * np.tan(group.mean()) for group in np.array_split(angles, 3)]
    np.testing.assert_allclose(positions, expected)
    assert positions[0] > 0 > positions[-1]
    with pytest.raises(ValueError, match="groups"):
        base.subplane_wave_compounding(data, 8)


def test_virtual_coherence_identities():
    rng = np.random.default_rng(0)
    trace = rng.standard_normal((3, 40)) + 1j * rng.standard_normal((3, 40))
    identical = np.broadcast_to(trace[:, :, None, None], (3, 40, 5, 4))
    np.testing.assert_allclose(base.virtual_coherence(identical), 1.0)
    noise = rng.standard_normal((3, 400, 5, 4)) + 1j * rng.standard_normal((3, 400, 5, 4))
    coherence = base.virtual_coherence(noise)
    assert coherence.shape == (9, 7)
    assert coherence[4, 3] == pytest.approx(1.0)
    off = np.delete(coherence.ravel(), 4 * 7 + 3)
    assert np.abs(off).max() < 0.1


def test_ellipse_axis_and_mode_maps():
    lag = np.arange(-10, 11) * 0.2e-3
    dx, dy = (axis.ravel() for axis in np.meshgrid(lag, lag, indexing="ij"))
    direction = np.deg2rad(30)
    along = dx * np.cos(direction) + dy * np.sin(direction)
    across = -dx * np.sin(direction) + dy * np.cos(direction)
    values = np.exp(-((along / 1e-3) ** 2) - (across / 0.3e-3) ** 2)
    assert base.ellipse_axis(dx, dy, values) == pytest.approx(30, abs=0.5)
    assert np.isnan(base.ellipse_axis(dx, dy, -values))
    coherence = np.zeros((5, 3))
    for config, axis in (("RC", 0), ("CR", 1)):
        mx, my, _ = base.mode_map(coherence, 0.2e-3, 0.5e-3, config)
        receive = (mx, my)[axis]
        assert np.abs(receive).max() == pytest.approx(2 * 0.2e-3)


def test_coherence_area_and_coherence_factor():
    rng = np.random.default_rng(1)
    trace = rng.standard_normal((2, 30)) + 1j * rng.standard_normal((2, 30))
    identical = np.repeat(trace[:, :, None], 8, axis=2)
    active = np.ones((2, 8), bool)
    active[1, 6:] = False
    np.testing.assert_allclose(base.coherence_area(identical, active), 1.0)
    np.testing.assert_allclose(base.coherence_factor(identical, active), 1.0)
    coherence = base.spatial_coherence(identical, active)
    assert np.isnan(coherence[1, 6:]).all()
    noise = rng.standard_normal((2, 2000, 8)) + 1j * rng.standard_normal((2, 2000, 8))
    assert np.all(base.coherence_area(noise, active) < 0.2)
    assert np.all(base.coherence_factor(noise, active) < 0.25)


def test_polar_ellipse_recovers_orientation_and_anisotropy():
    directions = np.arange(0, 180, 5.0)
    phi = np.deg2rad(directions - 30)
    radius = 1 / np.sqrt((np.cos(phi) / 2) ** 2 + np.sin(phi) ** 2)  # Ellipse with semi-axes 2 and 1 at 30 deg.
    theta, anisotropy = base.polar_ellipse(directions, radius)
    assert theta == pytest.approx(30, abs=0.1)
    assert anisotropy == pytest.approx(0.5, abs=1e-6)
    assert np.isnan(base.polar_ellipse(directions[:2], radius[:2])[0])


def test_fiber_phantom_mixtures_fields_and_disks():
    rng = np.random.default_rng(2)
    positions, _ = bti.fiber_phantom((0.0, 90.0), 6e-3, (6e-3, 7e-3), n_fibers=200, rng=rng, disk=True)
    assert np.hypot(positions[:, 0], positions[:, 2]).max() <= 3e-3
    field = compare.neighbours(26.0)
    np.testing.assert_allclose(field(np.array([0.0, -2e-3, 2e-3]), np.zeros(3)), [26.0, 45.0, 63.0])
    np.testing.assert_allclose(compare.neighbours(-26.0)(np.array([-2e-3]), np.zeros(1)), [-45.0])
    sparse = compare.sparse_bundles(26.0, 7.5e-3)(compare.Setup(), np.random.default_rng(0))[0]
    central = sparse[np.hypot(sparse[:, 0], sparse[:, 2]) < 0.5e-3][:, [0, 2]]
    _, vectors = np.linalg.eigh(np.cov(central.T))
    assert bti.angle_error(np.rad2deg(np.arctan2(vectors[1, 1], vectors[0, 1])), 26.0) < 2
    assert np.allclose(sparse[:, 1], 7.5e-3)


def test_paired_permutation_p():
    assert compare.paired_permutation_p(np.ones(5), np.ones(5)) == 1.0
    assert compare.paired_permutation_p(np.full(10, 2.0), np.ones(10)) == pytest.approx(2 / 1024)
    assert np.isnan(compare.paired_permutation_p(np.array([np.nan]), np.array([1.0])))
    assert 0 < compare.paired_permutation_p(np.arange(30.0), np.zeros(30)) < 0.01


def test_comparison_runs_every_method():
    setup = compare.Setup(
        elements=24, angle_count=9, fibers=150, subaperture=9, directions=4, groups=3, depths_m=(7.5e-3,)
    )
    report = compare.run(setup, sweep=(30.0, -30.0), extras=False)
    assert set(report["summary"]) == set(compare.ORDER)
    for method, summary in report["summary"].items():
        assert summary["n"] + summary["failed"] == 2, method
        assert summary["mirror_cases"] == summary["n"]
    assert report["summary"][compare.PHAM]["probe_motion"]
    assert report["summary"][compare.CROSS]["transmits"] == 2 * 9
    assert all(row["seconds"] >= 0 for row in report["rows"])


def test_comparison_rejects_invalid_arguments():
    for argv in (["--subaperture", "4"], ["--groups", "40"], ["--directions", "2"], ["--depths", "9"]):
        with pytest.raises(SystemExit, match="2"):
            compare.main(argv)
