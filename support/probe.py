"""Acquisition model of the Verasonics RC15gV row-column array on a Vantage NXT.

The probe is a 15 MHz array of 80 + 80 elements at 0.11 mm pitch with 80% fractional bandwidth
(Verasonics datasheet). Verasonics returns IQ data whose complex sampling rate is the relative
bandwidth a mode supports times the center frequency: BS100BW (100%) gives one IQ pair per carrier
period, and NS200BW (200%) gives two. BS100BW covers this probe's 80% bandwidth; NS200BW doubles the
samples. The IQ rate follows from the mode, not from the 125 MHz ADC clock of the Vantage NXT.
"""

CENTER_HZ = 15e6
PITCH_M = 0.11e-3
ELEMENTS = 80
FRACTIONAL_BANDWIDTH = 0.8
BANDWIDTH_HZ = FRACTIONAL_BANDWIDTH * CENTER_HZ  # Full -6 dB bandwidth.

SAMPLING_MODES = {"BS100BW": 1.0, "NS200BW": 2.0}  # IQ rate as a multiple of the center frequency.
DEFAULT_MODE = "BS100BW"

T_START_S = 2e-6  # Time of the first sample after transmit.
WINDOW_S = 18.4e-6  # Recorded fast-time window, covering 4-12 mm depth at the steering angles used.


def iq_rate_hz(mode=DEFAULT_MODE):
    """Complex IQ sampling rate delivered by a Verasonics sampling mode."""
    if mode not in SAMPLING_MODES:
        raise ValueError(f"Sampling mode must be one of {sorted(SAMPLING_MODES)}, not {mode!r}")
    return SAMPLING_MODES[mode] * CENTER_HZ


def sample_count(mode=DEFAULT_MODE):
    """IQ samples per channel covering the recorded window."""
    return round(WINDOW_S * iq_rate_hz(mode))
