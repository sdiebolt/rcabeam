"""Spinning-ball phantom, sampling-mode conversion and velocity estimator; Field II itself needs MATLAB."""

import numpy as np
import pytest

from validation.spinning_ball import field_ii


def _rotate(points, center, axis, angle):
    r = points - center
    return (
        r * np.cos(angle) + np.cross(axis, r) * np.sin(angle) + np.outer(r @ axis, axis) * (1 - np.cos(angle)) + center
    )


def test_axial_velocity_is_the_rate_of_change_of_depth():
    ball = field_ii.Ball(scatterers=200, omega=10.0)
    points, _ = ball.draw()
    dt = 1e-6
    moved = _rotate(points, np.asarray(ball.center), ball.unit_axis, ball.omega * dt)
    numeric = (moved[:, 2] - points[:, 2]) / dt
    np.testing.assert_allclose(ball.axial_velocity(points[:, 0], points[:, 1]), numeric, rtol=1e-4, atol=1e-7)


def test_scatterers_fill_the_ball_and_the_seed_reproduces_them():
    ball = field_ii.Ball(scatterers=500)
    points, amplitudes = ball.draw()
    assert ball.inside(points[:, 0], points[:, 1], points[:, 2]).all() and amplitudes.shape == (500,)
    again, _ = ball.draw()
    np.testing.assert_array_equal(points, again)


def test_every_transmission_is_scheduled_once_at_its_frame_time():
    sequence = field_ii.Sequence(angles_deg=(-4.0, 0.0, 4.0), frames=3, prf_hz=500.0)
    config, angle, frame, times = sequence.jobs()
    assert len(set(zip(config, angle, frame, strict=True))) == len(times) == 2 * 3 * 3
    assert set(config) == {1, 2} and set(angle) == {1, 2, 3}
    np.testing.assert_array_equal(times, frame / 500.0)


def test_transmit_offsets_keep_delays_positive_in_whole_carrier_periods():
    sequence = field_ii.Sequence(angles_deg=(-8.0, 0.0, 8.0))
    offsets = sequence.tx_offsets()
    half = 39.5 * 0.11e-3
    assert (offsets >= half * np.abs(np.sin(sequence.angles)) / field_ii.SOUND_SPEED).all()
    np.testing.assert_allclose(offsets * 15e6, np.round(offsets * 15e6), atol=1e-6)
    assert 0 < sequence.pulse_lag() < 1e-6


def test_window_starts_on_a_whole_carrier_period():
    start, samples = field_ii.Sequence().window(field_ii.Ball())
    assert start * 15e6 == pytest.approx(round(start * 15e6)) and samples > 100


@pytest.mark.parametrize("mode", ["bs100bw", "ideal-15", "ideal-30"])
def test_modes_recover_a_slowly_varying_baseband(mode):
    rate, start = field_ii.RF_RATE_HZ, 8e-6
    t = start + np.arange(240) / rate
    baseband = (1.0 + 0.001 * np.arange(240) / 4) * np.exp(-0.7j)  # A constant-phase envelope that barely changes.
    rf = np.real(baseband * np.exp(2j * np.pi * 15e6 * t)).astype(np.float32)[:, None]
    iq, iq_rate = field_ii.iq_from_rf(rf, start, mode)
    assert iq_rate == (rate / 2 if mode == "ideal-30" else rate / 4)
    middle = slice(20, len(iq) - 20)
    np.testing.assert_allclose(iq[middle, 0], baseband[:: int(rate / iq_rate)][: len(iq)][middle], rtol=0.02, atol=0.02)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        field_ii.iq_from_rf(np.zeros((8, 1), np.float32), 0.0, "bs50bw")


def test_retiming_evaluates_a_bandlimited_signal_earlier():
    n = np.arange(256)
    signal = np.sin(2 * np.pi * 0.11 * n) + 0.5 * np.cos(2 * np.pi * 0.23 * n + 0.4)
    for delay in (0.0, 0.25, 0.7):
        shifted = field_ii.retime(signal[:, None], delay)[:, 0]
        expected = np.sin(2 * np.pi * 0.11 * (n - delay)) + 0.5 * np.cos(2 * np.pi * 0.23 * (n - delay) + 0.4)
        np.testing.assert_allclose(shifted[16:-16], expected[16:-16], atol=6e-3)  # About 0.5% for 16 taps.


def test_retimed_direct_sampling_recovers_the_envelope_of_a_chirp():
    rate, start = field_ii.RF_RATE_HZ, 8e-6
    t = start + np.arange(480) / rate
    rng = np.random.default_rng(0)
    # A bandlimited complex envelope that changes quickly enough for the quarter-period lag to matter.
    spectrum = np.zeros(120, complex)
    spectrum[:14] = rng.normal(size=14) + 1j * rng.normal(size=14)
    spectrum[-14:] = rng.normal(size=14) + 1j * rng.normal(size=14)
    baseband = np.fft.ifft(spectrum, 120)
    baseband = np.interp(np.arange(480) / 4, np.arange(120), baseband.real) + 1j * np.interp(
        np.arange(480) / 4, np.arange(120), baseband.imag
    )
    rf = np.real(baseband * np.exp(2j * np.pi * 15e6 * t)).astype(np.float32)[:, None]
    ideal, _ = field_ii.iq_from_rf(rf, start, "ideal-15")
    plain, _ = field_ii.iq_from_rf(rf, start, "bs100bw")
    retimed, _ = field_ii.iq_from_rf(rf, start, "bs100bw-retimed")
    middle = slice(10, -10)
    error = lambda a: np.linalg.norm((a - ideal)[middle]) / np.linalg.norm(ideal[middle])  # noqa: E731
    assert error(retimed) < error(plain)


def test_anti_alias_keeps_the_sampled_band_and_removes_what_would_fold():
    n = np.arange(2000)
    rate = field_ii.RF_RATE_HZ
    inside = np.sin(2 * np.pi * 15e6 * n / rate)
    outside = np.sin(2 * np.pi * 2e6 * n / rate) + np.sin(2 * np.pi * 27e6 * n / rate)
    filtered = field_ii.anti_alias((inside + outside).astype(np.float32)[:, None])[:, 0]
    middle = slice(200, -200)
    assert np.std(filtered[middle] - inside[middle]) < 0.05
    with pytest.raises(ValueError, match="mode"):
        field_ii.iq_from_rf(np.zeros((8, 1), np.float32), 0.0, "bs100bw-bogus")


def test_rerunning_with_other_parameters_is_refused(tmp_path):
    params = dict(points=np.zeros((2, 3)), seed=7.0, field_ii_dir="/a")
    field_ii._check_parameters(params, tmp_path, "tx")
    (tmp_path / "tx").mkdir()
    (tmp_path / "tx" / "tx_00001.mat").touch()
    field_ii._check_parameters(dict(params, field_ii_dir="/b"), tmp_path, "tx")  # Same simulation.
    with pytest.raises(FileExistsError, match="other parameters"):
        field_ii._check_parameters(dict(params, seed=8.0), tmp_path, "tx")
    (tmp_path / "tx.sha256").unlink()
    with pytest.raises(FileExistsError):
        field_ii._check_parameters(params, tmp_path, "tx")


def test_field_ii_dir_must_be_set(monkeypatch):
    monkeypatch.delenv("FIELD_II_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="FIELD_II_DIR"):
        field_ii.field_ii_dir()
