"""Compare fast-time interpolation against the IQ sampling rate, using the same pulses sampled much faster.

For each IQ sampling rate, five point targets are acquired with the Verasonics RC15gV probe's pulse
(15 MHz, 80% bandwidth), beamformed with each interpolation mode, and compared with a reference
formed from the same pulses sampled at 500 MS/s. Each pulse has the anti-alias roll-off of its own
sampling rate, as acquired data would. A final mode upsamples the IQ by FFT zero-padding, a
bandwidth-preserving interpolation, before linear beamforming.

Rates: 15 MS/s is BS100BW and 30 MS/s is NS200BW (see ``support/probe.py``); 62.5 and 125 MS/s are
what a custom Vantage NXT sampling mode could deliver from its 125 MHz ADC. For timing, use
``python -m benchmarks.timing --interpolation MODE --output FILE`` and ``--compare``.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from rcabeam import beamform_ensemble
from support import probe
from support.scene import acquisition_geometry, simulate_channels

MODES = ("nearest", "linear", "cubic")
UPSAMPLED = "linear + FFT upsampling"
REFERENCE_HZ = 500e6
IDEAL_UPSAMPLE = 8  # Cubic after this much FFT upsampling stands in for ideal reconstruction of the samples.
WINDOW_S, T_START = probe.WINDOW_S, probe.T_START_S
DEFAULT_RATES_HZ = (15e6, 30e6, 62.5e6, 125e6)


def fft_upsample(iq, factor):
    """Upsample complex IQ along the first axis by zero-padding its spectrum (bandwidth-preserving)."""
    n = iq.shape[0]
    spectrum = np.fft.fft(iq, axis=0)
    padded = np.zeros((n * factor, *iq.shape[1:]), spectrum.dtype)
    half = n // 2
    padded[:half] = spectrum[:half]
    padded[-(n - half) :] = spectrum[half:]
    if n % 2 == 0:  # Split the Nyquist bin between both sides to keep the result symmetric.
        padded[half] *= 0.5
        padded[-half] = padded[half]
    return np.fft.ifft(padded, axis=0) * factor


def _relative_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _channels(angles, geom, rate_hz, bandwidth_hz):
    scaled = replace(geom, fs=rate_hz)
    samples = round(WINDOW_S * rate_hz)
    rc, cr = simulate_channels(scaled, angles, samples, T_START, bandwidth_hz)
    return scaled, rc[..., None], cr[..., None]


def _beamform(angles, grid, geom, rc, cr, mode):
    return beamform_ensemble(rc, cr, angles, T_START, grid, geom, interpolation=mode)[..., 0]


def run(*, grid=24, elements=24, angles=8, rates_hz=DEFAULT_RATES_HZ, bandwidth_hz=probe.BANDWIDTH_HZ, upsample=4):
    """Return IQ and power errors for each (IQ rate, interpolation) against the 500 MS/s reference."""
    angle_values, axes, geom = acquisition_geometry(grid, elements, angles)
    reference_geom, *reference_data = _channels(angle_values, geom, REFERENCE_HZ, bandwidth_hz)
    reference = _beamform(angle_values, axes, reference_geom, *reference_data, "cubic")
    rows = []
    for rate in rates_hz:
        scaled, rc, cr = _channels(angle_values, geom, rate, bandwidth_hz)
        ideal_geom = replace(scaled, fs=rate * IDEAL_UPSAMPLE)
        ideal = _beamform(
            angle_values, axes, ideal_geom, fft_upsample(rc, IDEAL_UPSAMPLE), fft_upsample(cr, IDEAL_UPSAMPLE), "cubic"
        )
        candidates = {mode: (scaled, rc, cr, mode) for mode in MODES}
        if upsample > 1:
            fast = replace(scaled, fs=rate * upsample)
            candidates[UPSAMPLED] = (fast, fft_upsample(rc, upsample), fft_upsample(cr, upsample), "linear")
        for name, (candidate_geom, candidate_rc, candidate_cr, mode) in candidates.items():
            iq = _beamform(angle_values, axes, candidate_geom, candidate_rc, candidate_cr, mode)
            rows.append(
                {
                    "iq_rate_hz": rate,
                    "samples_per_channel": rc.shape[0],
                    "interpolation": name,
                    "iq_error": _relative_l2(iq, reference),
                    "power_error": _relative_l2(np.abs(iq) ** 2, np.abs(reference) ** 2),
                    "iq_error_vs_ideal": _relative_l2(iq, ideal),
                    "power_error_vs_ideal": _relative_l2(np.abs(iq) ** 2, np.abs(ideal) ** 2),
                }
            )
    return {
        "reference_hz": REFERENCE_HZ,
        "bandwidth_hz": bandwidth_hz,
        "carrier_hz": geom.f_demod,
        "upsample_factor": upsample,
        "grid": grid,
        "elements": elements,
        "rows": rows,
    }


def render(console, report):
    table = Table(
        title=f"Interpolation error against {report['reference_hz'] / 1e6:g} MS/s data "
        f"({report['bandwidth_hz'] / 1e6:g} MHz pulse bandwidth, {report['carrier_hz'] / 1e6:g} MHz carrier)"
    )
    table.add_column("IQ rate", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("Interpolation")
    table.add_column("IQ error", justify="right")
    table.add_column("Power error", justify="right")
    table.add_column("IQ interp.", justify="right")
    table.add_column("Power interp.", justify="right")
    previous = None
    for row in report["rows"]:
        first = row["iq_rate_hz"] != previous
        previous = row["iq_rate_hz"]
        name = row["interpolation"]
        if name == UPSAMPLED:
            name = f"linear after {report['upsample_factor']}x FFT upsampling"
        table.add_row(
            f"{row['iq_rate_hz'] / 1e6:g} MS/s" if first else "",
            str(row["samples_per_channel"]) if first else "",
            name,
            f"{row['iq_error']:.2%}",
            f"{row['power_error']:.2%}",
            f"{row['iq_error_vs_ideal']:.2%}",
            f"{row['power_error_vs_ideal']:.2%}",
            end_section=name.startswith("linear after"),
        )
    console.print(table)
    console.print(
        "[dim]Same five point targets as the timing benchmark, on a reduced grid; relative L2 difference over the volume. "
        "IQ/Power error: against the 500 MS/s reference, so it includes signal the sampling rate cannot capture. "
        "Interp.: against the ideal (8x FFT-upsampled, cubic) reconstruction of the same samples, which "
        f"isolates the interpolation. Samples cover the same {WINDOW_S * 1e6:.1f} us window.[/dim]"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, default=24, help="Voxels along each axis (default: %(default)s)")
    parser.add_argument("--elements", type=int, default=24, help="Elements per aperture (default: %(default)s)")
    parser.add_argument("--angles", type=int, default=8, help="Plane-wave angles (default: %(default)s)")
    parser.add_argument(
        "--bandwidth-mhz",
        type=float,
        default=probe.BANDWIDTH_HZ / 1e6,
        help="Full -6 dB pulse bandwidth (default: %(default)g)",
    )
    parser.add_argument(
        "--rates-mhz",
        type=float,
        nargs="+",
        default=[r / 1e6 for r in DEFAULT_RATES_HZ],
        help="IQ sampling rates (default: %(default)s)",
    )
    parser.add_argument(
        "--upsample",
        type=int,
        default=4,
        help="FFT upsampling factor of the last mode; 1 disables it (default: %(default)s)",
    )
    parser.add_argument("--output", type=Path, help="Save the errors as JSON")
    args = parser.parse_args(argv)
    if min(args.grid, args.elements, args.angles, args.upsample) < 1 or args.bandwidth_mhz <= 0:
        parser.error("Dimensions, upsampling and bandwidth must be positive")
    if any(rate <= args.bandwidth_mhz for rate in args.rates_mhz):
        parser.error("IQ sampling rates must exceed the pulse bandwidth")
    report = run(
        grid=args.grid,
        elements=args.elements,
        angles=args.angles,
        rates_hz=tuple(rate * 1e6 for rate in args.rates_mhz),
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        upsample=args.upsample,
    )
    render(Console(), report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    main()
