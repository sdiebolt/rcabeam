"""Verasonics RC15gV row-column array: 15 MHz, 80 + 80 elements, 0.11 mm pitch, 80% bandwidth.

Verasonics IQ modes sample at a multiple of the center frequency: BS100BW (one IQ pair per period,
enough for this probe's bandwidth) gives 15 MS/s and NS200BW gives 30 MS/s.
"""

CENTER_HZ = 15e6
PITCH_M = 0.11e-3
ELEMENTS = 80
FRACTIONAL_BANDWIDTH = 0.8
BANDWIDTH_HZ = FRACTIONAL_BANDWIDTH * CENTER_HZ  # Full -6 dB bandwidth.
RF_RATE_HZ = 4 * CENTER_HZ  # Verasonics RF sampling: four samples per period.

SAMPLING_MODES = {"BS100BW": 1.0, "NS200BW": 2.0}  # IQ rate as a multiple of the center frequency.
DEFAULT_MODE = "BS100BW"

T_START_S = 2e-6  # Time of the first sample after transmit.
WINDOW_S = 18.4e-6  # Recorded window, covering 4-12 mm depth at the steering angles used.


def iq_rate_hz(mode=DEFAULT_MODE):
    """Complex IQ sampling rate of a Verasonics sampling mode.

    Parameters
    ----------
    mode : str, default: "BS100BW"
        A key of `SAMPLING_MODES`.

    Returns
    -------
    float
        Sampling rate in hertz.

    Raises
    ------
    ValueError
        Unknown mode.
    """
    if mode not in SAMPLING_MODES:
        raise ValueError(f"Sampling mode must be one of {sorted(SAMPLING_MODES)}, not {mode!r}")
    return SAMPLING_MODES[mode] * CENTER_HZ


def sample_count(mode=DEFAULT_MODE):
    """IQ samples per channel covering the recorded window.

    Parameters
    ----------
    mode : str, default: "BS100BW"
        A key of `SAMPLING_MODES`.

    Returns
    -------
    int
        Number of samples.
    """
    return round(WINDOW_S * iq_rate_hz(mode))
