"""The interpolation accuracy experiment separates signal the rate cannot capture from interpolation error."""

import importlib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda_extension


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("benchmark_interpolation")


@pytest.mark.parametrize("samples", [16, 17])
def test_fft_upsampling_is_exact_for_bandlimited_signals(experiment, samples):
    n, factor = samples, 4
    bins = np.array([0, 1, 2, 3, -1, -3]) if n == 16 else np.array([0, 1, 4, -2, -8])  # Below Nyquist.
    amplitudes = np.arange(1, len(bins) + 1) * (1 + 0.5j)
    t = np.arange(n)[:, None, None]
    signal = (amplitudes * np.exp(2j * np.pi * bins * t / n)).sum(-1)
    fine = np.arange(n * factor)[:, None, None] / factor
    expected = (amplitudes * np.exp(2j * np.pi * bins * fine / n)).sum(-1)
    np.testing.assert_allclose(experiment.fft_upsample(signal, factor), expected, atol=1e-10)


def test_rate_limits_what_is_captured_and_upsampling_removes_interpolation_error(experiment):
    report = experiment.run(grid=6, elements=8, angles=3, rates_hz=(15e6, 30e6), upsample=4)
    rows = {(r["iq_rate_hz"], r["interpolation"]): r for r in report["rows"]}
    assert set(rows) == {(rate, m) for rate in (15e6, 30e6) for m in (*experiment.MODES, experiment.UPSAMPLED)}
    low = {m: rows[15e6, m]["iq_error_vs_ideal"] for m in (*experiment.MODES, experiment.UPSAMPLED)}
    assert low[experiment.UPSAMPLED] < low["cubic"] < low["linear"]
    # A higher rate captures more of the pulse, whatever the interpolation.
    assert all(rows[30e6, m]["iq_error"] < rows[15e6, m]["iq_error"] for m in experiment.MODES)


def test_rejects_invalid_arguments(experiment):
    with pytest.raises(SystemExit, match="2"):
        experiment.main(["--grid", "0"])
    with pytest.raises(SystemExit, match="2"):
        experiment.main(["--rates-mhz", "10"])  # Not above the 12 MHz bandwidth.
