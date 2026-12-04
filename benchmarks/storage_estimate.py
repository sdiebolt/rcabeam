"""Estimate acquisition storage for an RCA, a 2D linear probe and a fully populated matrix (FPM)."""

import argparse

import numpy as np
from rich.console import Console
from rich.table import Table

from rcabeam.sim import depth_axis
from support import probe

# Published 32 x 32 (1024-channel) FPM sequence: 5 plane waves at 500 volumes/s.
FPM_REFERENCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC11697013/"


def _fmt_bytes(n_bytes: float) -> str:
    """Format bytes in binary units."""
    value = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TiB"


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--minutes", type=float, default=60.0, help="recording length (default: 60)")
    add("--volume-rate", type=float, default=500.0, help="compounded volumes or frames per second (default: 500)")
    add("--ensemble", type=int, default=200, help="volumes or frames per power Doppler image (default: 200)")
    add("--samples", type=int, default=1100, help="RF samples per firing and channel (default: 1100)")
    add(
        "--sampling-mode",
        choices=tuple(probe.SAMPLING_MODES),
        default=probe.DEFAULT_MODE,
        help=f"Verasonics IQ mode of the demodulated data (default: {probe.DEFAULT_MODE})",
    )
    add("--pd-dtype", choices=("float32", "float64"), default="float32", help="power Doppler type (default: float32)")
    add("--min-depth", type=float, default=4e-3, help="first depth in meters (default: 4e-3)")
    add("--max-depth", type=float, default=12e-3, help="last depth in meters (default: 12e-3)")
    add("--depth-step", type=float, help="largest depth step in meters (default: half a wavelength)")
    add("--elements", type=int, default=80, help="RCA elements per aperture (default: 80)")
    add("--angles", type=int, default=16, help="RCA angles per aperture (default: 16)")
    add("--grid", type=int, default=80, help="RCA lateral points per axis (default: 80)")
    add("--linear-elements", type=int, default=128, help="linear-probe elements (default: 128)")
    add("--linear-firings", type=int, default=30, help="firings per linear frame (default: 30)")
    add(
        "--linear-pd-grid",
        type=int,
        nargs=2,
        default=(128, 180),
        metavar=("X", "Z"),
        help="linear image pixels along x and z (default: 128 180)",
    )
    add("--fpm-firings", type=int, default=5, help="plane waves per FPM volume (default: 5)")
    add(
        "--fpm-grid",
        type=int,
        nargs=2,
        default=(94, 94),
        metavar=("X", "Y"),
        help="FPM lateral points along x and y (default: 94 94)",
    )
    return parser


def main(argv=None):
    """Print storage sizes and data rates for each probe.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv``.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if not np.isfinite([args.minutes, args.volume_rate]).all() or min(args.minutes, args.volume_rate) <= 0:
        parser.error("duration and volume rate must be finite and positive")
    counts = (*args.fpm_grid, *args.linear_pd_grid, args.grid, args.elements, args.linear_elements, args.angles)
    if min(*counts, args.linear_firings, args.fpm_firings, args.samples, args.ensemble) < 1:
        parser.error("grids, channels, firings, samples and ensemble length must be positive")
    try:
        nz = len(depth_axis(args.min_depth, args.max_depth, probe.CENTER_HZ, spacing=args.depth_step))
    except ValueError as error:
        parser.error(str(error))
    seconds = args.minutes * 60
    n_volumes = seconds * args.volume_rate
    iq_per_rf = probe.iq_rate_hz(args.sampling_mode) / probe.RF_RATE_HZ
    linear = f"{args.linear_pd_grid[0]} x {args.linear_pd_grid[1]} pixels (x/z)"
    probes = (
        ("RCA", f"{args.elements} + {args.elements} elements", args.grid**2 * nz, args.elements, 2 * args.angles),
        (
            "2D linear",
            f"{args.linear_elements} elements",
            np.prod(args.linear_pd_grid),
            args.linear_elements,
            args.linear_firings,
        ),
        ("FPM", "32 x 32 elements", np.prod(args.fpm_grid) * nz, 1024, args.fpm_firings),
    )
    grids = {
        "RCA": f"{args.grid} x {args.grid} x {nz} voxels (x/y/z)",
        "2D linear": linear,
        "FPM": f"{args.fpm_grid[0]} x {args.fpm_grid[1]} x {nz} voxels (x/y/z)",
    }

    console = Console()
    console.print(
        f"{args.minutes:g} min · {n_volumes:,.0f} volumes/frames at {args.volume_rate:g} Hz · "
        f"{n_volumes / args.ensemble:,.1f} ensembles of {args.ensemble}"
    )
    for name, layout, n_points, n_channels, n_firings in probes:
        console.print(
            f"\n{name}: {layout}, {n_channels} receive channels, {n_firings} firings per volume/frame "
            f"({n_firings * args.volume_rate / 1000:g} kHz PRF); grid {grids[name]}"
        )
        rf_rate = args.samples * n_channels * n_firings * args.volume_rate * 2  # int16.
        rates = (
            ("raw RF int16", rf_rate),
            (f"raw IQ int16 {args.sampling_mode}", rf_rate * 2 * iq_per_rf),  # Two int16 per IQ sample.
            ("beamformed IQ complex64", n_points * args.volume_rate * 8),
            (
                f"power Doppler {args.pd_dtype}",
                n_points * args.volume_rate * np.dtype(args.pd_dtype).itemsize / args.ensemble,
            ),
        )
        table = Table(title=f"{name} storage")
        table.add_column("Data", style="cyan")
        table.add_column("Total", justify="right")
        table.add_column("GB/s", justify="right")
        for label, bytes_per_second in rates:
            table.add_row(label, _fmt_bytes(bytes_per_second * seconds), f"{bytes_per_second / 1e9:.6f}")
        console.print(table)
    console.print(
        f"GB/s is decimal (10^9 bytes); totals are binary. RF is sampled at {probe.RF_RATE_HZ / 1e6:g} MS/s, "
        f"IQ at {probe.iq_rate_hz(args.sampling_mode) / 1e6:g} MS/s. FPM sequence: {FPM_REFERENCE}; "
        "samples, grids and ensemble length are assumptions.",
        style="dim",
    )


if __name__ == "__main__":
    main()
