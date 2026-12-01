"""Spinning-ball phantom, sampling-mode conversion and velocity estimator; Field II itself needs MATLAB."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def field_ii(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("_support.field_ii")


def _rotate(points, center, axis, angle):
    r = points - center
    return (
        r * np.cos(angle) + np.cross(axis, r) * np.sin(angle) + np.outer(r @ axis, axis) * (1 - np.cos(angle)) + center
    )


def test_axial_velocity_is_the_rate_of_change_of_depth(field_ii):
    ball = field_ii.Ball(scatterers=200, omega=10.0)
    points, _ = ball.draw()
    dt = 1e-6
    moved = _rotate(points, np.asarray(ball.center), ball.unit_axis, ball.omega * dt)
    numeric = (moved[:, 2] - points[:, 2]) / dt
    np.testing.assert_allclose(ball.axial_velocity(points[:, 0], points[:, 1]), numeric, rtol=1e-4, atol=1e-7)


def test_scatterers_fill_the_ball_and_the_seed_reproduces_them(field_ii):
    ball = field_ii.Ball(scatterers=500)
    points, amplitudes = ball.draw()
    assert ball.inside(points[:, 0], points[:, 1], points[:, 2]).all() and amplitudes.shape == (500,)
    again, _ = ball.draw()
    np.testing.assert_array_equal(points, again)


def test_every_transmission_is_scheduled_once_with_ordered_times(field_ii):
    sequence = field_ii.Sequence(angles_deg=(-4.0, 0.0, 4.0), frames=3, prf_hz=500.0, tx_prf_hz=10_000.0)
    config, angle, frame, times = sequence.jobs()
    assert len(set(zip(config, angle, frame, strict=True))) == len(times) == 2 * 3 * 3
    assert set(config) == {1, 2} and set(angle) == {1, 2, 3}
    within = times - frame / 500.0
    assert within.min() == 0.0 and within.max() == pytest.approx(5 / 10_000.0)
    assert (field_ii.Sequence(frames=2).jobs()[3] == field_ii.Sequence(frames=2).jobs()[2] / 500.0).all()


def test_transmit_offsets_keep_delays_positive_in_whole_carrier_periods(field_ii):
    sequence = field_ii.Sequence(angles_deg=(-8.0, 0.0, 8.0))
    offsets = sequence.tx_offsets()
    half = 39.5 * 0.11e-3
    assert (offsets >= half * np.abs(np.sin(sequence.angles)) / field_ii.SOUND_SPEED).all()
    np.testing.assert_allclose(offsets * 15e6, np.round(offsets * 15e6), atol=1e-6)
    assert 0 < sequence.pulse_lag() < 1e-6


def test_window_starts_on_a_whole_carrier_period(field_ii):
    start, samples = field_ii.Sequence().window(field_ii.Ball())
    assert start * 15e6 == pytest.approx(round(start * 15e6)) and samples > 100


@pytest.mark.parametrize("mode", ["bs100bw", "ideal-15", "ideal-30"])
def test_modes_recover_a_slowly_varying_baseband(field_ii, mode):
    rate, start = field_ii.RF_RATE_HZ, 8e-6
    t = start + np.arange(240) / rate
    baseband = (1.0 + 0.001 * np.arange(240) / 4) * np.exp(-0.7j)  # A constant-phase envelope that barely changes.
    rf = np.real(baseband * np.exp(2j * np.pi * 15e6 * t)).astype(np.float32)[:, None]
    iq, iq_rate = field_ii.iq_from_rf(rf, start, mode)
    assert iq_rate == (rate / 2 if mode == "ideal-30" else rate / 4)
    middle = slice(20, len(iq) - 20)
    np.testing.assert_allclose(iq[middle, 0], baseband[:: int(rate / iq_rate)][: len(iq)][middle], rtol=0.02, atol=0.02)


def test_unknown_mode_is_rejected(field_ii):
    with pytest.raises(ValueError, match="mode"):
        field_ii.iq_from_rf(np.zeros((8, 1), np.float32), 0.0, "bs50bw")


@pytest.mark.parametrize("velocity", [-8e-3, 0.0, 5e-3])
def test_kasai_recovers_the_axial_velocity(field_ii, velocity):
    prf = 500.0
    phase = -4 * np.pi * 15e6 * velocity / (field_ii.SOUND_SPEED * prf)
    iq = np.exp(1j * phase * np.arange(16))[None, :] * np.ones((3, 1))
    np.testing.assert_allclose(field_ii.kasai_axial_velocity(iq, prf), velocity, atol=1e-9)
