"""Checks for bandwidth-controlled, anti-aliased synthetic IQ."""

import numpy as np
import pytest

from rcabeam.sim import sample_bandlimited_pulse


def test_pulse_bandwidth_and_sampling() -> None:
    """The 20 MS/s pulse has a full 15 MHz -6 dB band and zero Nyquist response."""
    fs, bandwidth, nsamp = 20e6, 15e6, 400
    pulse = sample_bandlimited_pulse(np.array([10e-6]), nsamp, 0.0, fs, bandwidth)[:, 0]
    spectrum = np.abs(np.fft.rfft(pulse))
    assert np.all(np.isfinite(pulse))
    assert pulse[200] == pytest.approx(1.0)
    assert 20 * np.log10(spectrum[150] / spectrum[0]) == pytest.approx(-6.0)
    assert spectrum[-1] / spectrum[0] < 1e-12


def test_linear_interpolation_peak_loss() -> None:
    """Quantify the existing linear interpolator's worst fractional-delay peak loss."""
    fs = 20e6
    fractions = np.linspace(0, 1, 101)
    delays = (200 + fractions) / fs
    pulse = sample_bandlimited_pulse(delays, 800, 0.0, fs, 15e6)
    channels = np.arange(len(fractions))
    peaks = (1 - fractions) * pulse[200, channels] + fractions * pulse[201, channels]
    # This is an accuracy ceiling, not proof that Nyquist sampling preserves DAS amplitude.
    assert peaks.max() == pytest.approx(1)
    assert 0.77 < peaks.min() < 0.78


@pytest.mark.parametrize("fs, bandwidth", [(15e6, 15e6), (10e6, 15e6), (20e6, 0), (np.nan, 15e6)])
def test_invalid_pulse_sampling(fs: float, bandwidth: float) -> None:
    """Reject rates without an anti-alias transition band and invalid bandwidths."""
    with pytest.raises(ValueError):
        sample_bandlimited_pulse(np.array([10e-6]), 400, 0.0, fs, bandwidth)


@pytest.mark.parametrize("samples", [31, 32])
def test_real_fft_pulse_matches_full_spectrum(samples):
    fs, bw = 20e6, 15e6
    delays = np.array([0.0, 7.25 / fs])
    freq = np.fft.fftfreq(samples, 1 / fs)
    spectrum = np.exp(-4 * (6 * np.log(10) / 20) * (freq / bw) ** 2)
    taper = np.clip((2 * abs(freq) - bw) / (fs - bw), 0, 1)
    spectrum *= (1 + np.cos(np.pi * taper)) / 2
    shifted = spectrum[:, None] * np.exp(-2j * np.pi * freq[:, None] * delays)
    expected = np.fft.ifft(shifted, axis=0).real * (samples / spectrum.sum())
    np.testing.assert_allclose(sample_bandlimited_pulse(delays, samples, 0, fs, bw), expected, atol=1e-14)
