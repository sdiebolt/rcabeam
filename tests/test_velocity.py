"""Kasai and XDoppler axial velocity estimators on synthetic slow-time signals."""

import numpy as np
import pytest

from rcabeam.velocity import _box_mean, kasai_velocity, nyquist_velocity, xdoppler_velocity

F0, PERIOD = 15e6, 2e-3


def _phase_per_period(velocity):
    return -4 * np.pi * F0 * velocity * PERIOD / 1540.0  # IQ phase advance of motion away from the probe.


def _signals(velocity, frames=32, voxels=400, offset=None, seed=0):
    """RC and CR slow-time signals of one flow, with a voxel-dependent phase offset between the apertures."""
    rng = np.random.default_rng(seed)
    phi_rc = rng.uniform(-np.pi, np.pi, voxels)
    delta = rng.uniform(-1.0, 1.0, voxels) if offset is None else np.full(voxels, offset)  # RC minus CR phase.
    advance = np.reshape(_phase_per_period(velocity), (-1, 1))  # Scalar or per-voxel velocity.
    i = np.arange(frames)
    rc = np.exp(1j * (phi_rc[:, None] + advance * i))
    cr = np.exp(1j * (phi_rc[:, None] - delta[:, None] + advance * (i + 0.5)))  # Half a period later.
    return rc, cr


@pytest.mark.parametrize("velocity", [-9e-3, -2e-3, 0.0, 4e-3, 9e-3])
def test_kasai_recovers_velocity_below_its_nyquist_limit(velocity):
    rc, _ = _signals(velocity)
    np.testing.assert_allclose(kasai_velocity(rc, PERIOD, F0), velocity, atol=1e-9)


@pytest.mark.parametrize("velocity", [-9e-3, -2e-3, 0.0, 4e-3, 9e-3])
def test_xdoppler_cancels_the_aperture_phase_offset(velocity):
    rc, cr = _signals(velocity)
    np.testing.assert_allclose(xdoppler_velocity(rc, cr, PERIOD, F0), velocity, atol=1e-9)
    # One half-lag alone does not: its phase mixes the Doppler shift with the offset.
    single = -1540.0 * np.angle(np.sum(cr * np.conj(rc), axis=-1)) / (2 * np.pi * F0 * PERIOD)
    assert np.abs(single - velocity).max() > 1e-3


def test_xdoppler_reaches_twice_the_nyquist_velocity_of_kasai_when_the_offset_is_small():
    kasai_limit = nyquist_velocity(PERIOD, F0)
    assert nyquist_velocity(PERIOD, F0, estimator="xdoppler") == pytest.approx(2 * kasai_limit)
    velocity = 1.5 * kasai_limit
    rc, cr = _signals(velocity, offset=0.0)
    assert xdoppler_velocity(rc, cr, PERIOD, F0).mean() == pytest.approx(velocity, rel=1e-6)
    assert kasai_velocity(rc, PERIOD, F0).mean() == pytest.approx(velocity - 2 * kasai_limit, rel=1e-6)  # Aliased.


def test_box_mean_matches_a_direct_average_with_repeated_edges(random_iq):
    values = random_iq(np.random.default_rng(1), (5, 6, 4), complex)
    out = _box_mean(values, 3, (0, 1, 2))
    padded = np.pad(values, 1, mode="edge")
    expected = np.empty_like(values)
    for x in range(5):
        for z in range(6):
            for y in range(4):
                expected[x, z, y] = padded[x : x + 3, z : z + 3, y : y + 3].mean()
    np.testing.assert_allclose(out, expected)
    assert _box_mean(values, 1, (0, 1, 2)) is values


def test_spatial_window_averages_the_correlations_before_the_phase(random_iq):
    velocities = np.random.default_rng(2).uniform(-6e-3, 6e-3, 27)
    rc, cr = _signals(velocities, voxels=27)
    noise = random_iq(np.random.default_rng(3), (2, *rc.shape), complex)
    rc, cr = (v.reshape(3, 3, 3, -1) for v in (rc + 0.5 * noise[0], cr + 0.5 * noise[1]))
    plain = xdoppler_velocity(rc, cr, PERIOD, F0)
    smoothed = xdoppler_velocity(rc, cr, PERIOD, F0, window=3)
    first, second = (
        _box_mean(np.sum(a * np.conj(b), axis=-1), 3, (0, 1, 2)) for a, b in ((cr, rc), (rc[..., 1:], cr[..., :-1]))
    )
    expected = -1540.0 * (np.angle(first) + np.angle(second)) / (4 * np.pi * F0 * PERIOD)
    np.testing.assert_allclose(smoothed, expected, rtol=1e-12, atol=1e-12)
    # Averaging the velocities instead gives a different map.
    assert not np.allclose(smoothed, _box_mean(plain, 3, (0, 1, 2)), rtol=1e-3, atol=1e-6)


def test_invalid_inputs_are_rejected():
    rc, cr = _signals(0.0, voxels=4)
    with pytest.raises(ValueError, match="same shape"):
        xdoppler_velocity(rc, cr[:, :-1], PERIOD, F0)
    with pytest.raises(ValueError, match="window"):
        xdoppler_velocity(rc, cr, PERIOD, F0, window=0)
    with pytest.raises(ValueError, match="estimator"):
        nyquist_velocity(PERIOD, F0, estimator="other")
