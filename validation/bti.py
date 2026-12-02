"""Check Cross-BTI and FMAS-BTI fiber orientations on simulated fiber phantoms.

Each phantom holds straight fibers parallel to the probe surface at one in-plane orientation (or
isotropic speckle as a control). Its RC and CR channel data are simulated with point scatterers,
and the coherence map of a central kernel gives a fiber direction and a 2-D fractional anisotropy
(``rcabeam.bti.tensor_orientation``), scored against the true orientation.

The defaults follow the single-phantom example of rca-ultrafast: a 64 + 64 array at 0.2 mm
pitch, 6 MHz, 16 + 16 plane waves over +-15 degrees, fibers at 6.8-8.2 mm, a 10 x 10 element kernel
with a 21-sample depth window at 7.5 mm and 25-element sub-apertures. There are no rotated-probe
references here; this checks the estimators against the simulated truth only.

The simulator is first order: each scatterer adds a Gaussian-envelope echo at its plane-wave
transmit plus closest-point receive delay, the model of ``rcabeam.sim.simulate_point``. Line elements
are infinite, there is no attenuation or directivity, and the beamformer shares the delay model, so
the errors are best-case.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table

from rcabeam.bti import METHODS, bti_coherence, tensor_orientation
from rcabeam.sim import RCAGeometry

CENTER_HZ = 6e6
SOUND_SPEED = 1540.0
PITCH_M = 0.2e-3
SIGMA_T = 0.15e-6  # Gaussian envelope of the pulse.
T_START = 6e-6
SAMPLES = 260
NOISE = 0.05  # White noise RMS relative to the channel RMS, independent for RC and CR.
Z_RANGE = (6.8e-3, 8.2e-3)
KERNEL_DEPTH = 7.5e-3
HALF_WINDOW = 10  # Depth samples on either side of the kernel centre.
DEFAULT_ORIENTATIONS = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
NAMES = {"cross": "Cross-BTI", "fmas": "FMAS-BTI"}


def probe(elements: int) -> RCAGeometry:
    """Square RCA with ``elements`` + ``elements`` lines, full receive aperture."""
    positions = (np.arange(elements) - (elements - 1) / 2) * PITCH_M
    return RCAGeometry(positions, positions, c=SOUND_SPEED, fs=4 * CENTER_HZ, f_demod=CENTER_HZ, fnumber=None)


def fiber_phantom(
    theta_deg: float | None,
    extent_m: float,
    z_range: tuple[float, float],
    *,
    n_fibers: int,
    rng: np.random.Generator,
    fiber_length: float = 1.5e-3,
    wavelength: float = SOUND_SPEED / CENTER_HZ,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scatterer positions ``(S, 3)`` as ``(x, z, y)`` and amplitudes ``(S,)`` in a square slab.

    Fibers are straight segments in the (x, y) plane at ``theta_deg`` from x, with scatterers every
    quarter wavelength (25% jitter) and one random amplitude per fiber, varied by 20% per scatterer.
    ``theta_deg=None`` gives isotropic speckle with the same scatterer count.
    """
    half = extent_m / 2
    spacing = wavelength / 4
    per_fiber = round(fiber_length / spacing)
    if theta_deg is None:
        count = n_fibers * per_fiber
        positions = np.column_stack(
            [rng.uniform(-half, half, count), rng.uniform(*z_range, count), rng.uniform(-half, half, count)]
        )
        return positions, rng.standard_normal(count)
    centres = np.column_stack(
        [rng.uniform(-half, half, n_fibers), rng.uniform(*z_range, n_fibers), rng.uniform(-half, half, n_fibers)]
    )
    offsets = (np.arange(per_fiber) - (per_fiber - 1) / 2) * spacing
    offsets = offsets[None, :] + rng.uniform(-0.25, 0.25, (n_fibers, per_fiber)) * spacing
    angle = np.deg2rad(theta_deg)
    positions = np.stack(
        [
            centres[:, :1] + offsets * np.cos(angle),
            np.repeat(centres[:, 1:2], per_fiber, axis=1),
            centres[:, 2:] + offsets * np.sin(angle),
        ],
        axis=-1,
    ).reshape(-1, 3)
    amplitudes = (rng.standard_normal((n_fibers, 1)) * (1 + 0.2 * rng.standard_normal((n_fibers, per_fiber)))).ravel()
    inside = (np.abs(positions[:, 0]) <= half) & (np.abs(positions[:, 2]) <= half)
    return positions[inside], amplitudes[inside]


def simulate_scatterers(
    positions: NDArray[np.floating],
    amplitudes: NDArray[np.floating],
    geom: RCAGeometry,
    angles: NDArray[np.floating],
    samples: int,
    t_start: float,
    config: str,
    *,
    sigma_t: float = SIGMA_T,
    oversample: int = 8,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.complex64]:
    """RC or CR channel IQ ``(samples, channels, angles)`` of many point scatterers.

    Same model as summing ``rcabeam.sim.simulate_point`` with ``sigma_t`` over the scatterers, but
    each echo is deposited on a grid ``oversample`` times finer than the IQ rate, split between its
    two nearest points, and the grid is convolved once with the pulse and decimated. The relative
    error is about 2e-4 at ``oversample=8``. ``noise`` adds white complex noise with that RMS
    relative to the signal RMS.
    """
    if config not in ("RC", "CR"):
        raise ValueError("config must be 'RC' or 'CR'")
    x, z, y = (np.asarray(positions, dtype=np.float64)[:, i] for i in range(3))
    transmit_axis, receive_axis = (y, x) if config == "RC" else (x, y)
    elements = np.asarray(geom.x_el if config == "RC" else geom.y_el, dtype=np.float64)
    fine_rate = geom.fs * oversample
    half = int(np.ceil(4 * sigma_t * fine_rate))
    pulse = np.exp(-((np.arange(-half, half + 1) / fine_rate / sigma_t) ** 2))
    fine = samples * oversample + 2 * half  # Fine index j is the time t_start + (j - half) / fine_rate.
    out = np.zeros((samples, len(elements), len(angles)), np.complex64)
    receive = np.sqrt(z[None, :] ** 2 + (receive_axis[None, :] - elements[:, None]) ** 2) / geom.c
    rows = (np.arange(len(elements)) * fine)[:, None]
    for m, theta in enumerate(angles):
        tau = (z * np.cos(theta) + transmit_axis * np.sin(theta))[None, :] / geom.c + receive
        index = (tau - t_start) * fine_rate + half
        lower = np.floor(index)
        weight = index - lower
        lower = lower.astype(np.int64)
        echo = np.asarray(amplitudes)[None, :] * np.exp(-2j * np.pi * geom.f_demod * tau)
        echo *= (lower >= 0) & (lower < fine - 1)
        flat = (rows + np.clip(lower, 0, fine - 2)).ravel()
        grid = np.zeros(len(elements) * fine, np.complex128)
        for shift, share in ((0, 1 - weight), (1, weight)):
            values = (echo * share).ravel()
            grid += np.bincount(flat + shift, values.real, grid.size) + 1j * np.bincount(
                flat + shift, values.imag, grid.size
            )
        windows = np.lib.stride_tricks.sliding_window_view(grid.reshape(len(elements), fine), 2 * half + 1, axis=-1)
        out[:, :, m] = (windows[:, ::oversample][:, :samples] @ pulse).T
    if noise:
        rng = rng or np.random.default_rng()
        scale = noise * np.sqrt(np.mean(np.abs(out) ** 2) / 2)
        out += (scale * (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape))).astype(np.complex64)
    return out


def angle_error(estimate: float, truth: float) -> float:
    """Smallest difference between two axial directions in degrees, in ``[0, 90]``."""
    return float(abs((estimate - truth + 90) % 180 - 90))


def run(
    *,
    orientations: tuple[float, ...] = DEFAULT_ORIENTATIONS,
    isotropic: bool = True,
    elements: int = 64,
    angle_count: int = 16,
    n_fibers: int = 900,
    extent_m: float = 9e-3,
    kernel: int = 10,
    subaperture: int = 25,
    seed: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Simulate each phantom and score both estimators on the central kernel."""
    geom = probe(elements)
    angles = np.deg2rad(np.linspace(-15, 15, angle_count))
    first = elements // 2 - kernel // 2
    index = np.arange(first, first + kernel)
    depths = KERNEL_DEPTH + np.arange(-HALF_WINDOW, HALF_WINDOW + 1) * SOUND_SPEED / (2 * geom.fs)
    r_max = min(20, elements // 2 - (subaperture - 1) // 2 - 1)
    phantoms = [*orientations, *([None] if isotropic else [])]
    rows = []
    for number, theta in enumerate(phantoms):
        rng = np.random.default_rng([seed, number])
        positions, amplitudes = fiber_phantom(theta, extent_m, Z_RANGE, n_fibers=n_fibers, rng=rng)
        channels = [
            simulate_scatterers(positions, amplitudes, geom, angles, SAMPLES, T_START, config, noise=NOISE, rng=rng)
            for config in ("RC", "CR")
        ]
        for method in METHODS:
            coherence, lags = bti_coherence(
                *channels, angles, T_START, geom, index, index, depths, subaperture=subaperture, method=method
            )
            estimate, fa = tensor_orientation(coherence, lags, r_max=r_max)
            rows.append(
                {
                    "phantom": "isotropic" if theta is None else f"fibers {theta:g} deg",
                    "theta_true_deg": theta,
                    "method": NAMES[method],
                    "theta_deg": estimate,
                    "error_deg": None if theta is None else angle_error(estimate, theta),
                    "fa": fa,
                }
            )
        if progress:
            progress(f"{len(positions)} scatterers, phantom {number + 1}/{len(phantoms)} done")
    return {
        "elements": elements,
        "angles": angle_count,
        "pitch_m": PITCH_M,
        "center_hz": CENTER_HZ,
        "kernel_elements": kernel,
        "depth_samples": len(depths),
        "subaperture": subaperture,
        "r_max": r_max,
        "seed": seed,
        "rows": rows,
    }


def render(console: Console, report: dict) -> None:
    table = Table(
        title=f"BTI orientation on fiber phantoms ({report['elements']} + {report['elements']} elements, "
        f"{report['angles']} + {report['angles']} plane waves, sub-aperture {report['subaperture']})"
    )
    for name, justify in (("Phantom", "left"), ("Method", "left"), ("Estimate", "right"), ("Error", "right")):
        table.add_column(name, justify=justify)
    table.add_column("FA", justify="right")
    for row in report["rows"]:
        error = "-" if row["error_deg"] is None else f"{row['error_deg']:.1f} deg"
        table.add_row(row["phantom"], row["method"], f"{row['theta_deg']:.1f} deg", error, f"{row['fa']:.2f}")
    console.print(table)
    for name in NAMES.values():
        errors = [r["error_deg"] for r in report["rows"] if r["method"] == name and r["error_deg"] is not None]
        if errors:
            console.print(f"{name}: mean absolute error {np.mean(errors):.1f} deg over {len(errors)} orientations")


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orientations", type=float, nargs="*", default=list(DEFAULT_ORIENTATIONS))
    parser.add_argument("--no-isotropic", action="store_true", help="Skip the isotropic speckle control.")
    parser.add_argument("--elements", type=_positive, default=64, help="Elements per aperture.")
    parser.add_argument("--angles", type=_positive, default=16, help="Plane waves per aperture, over +-15 degrees.")
    parser.add_argument("--fibers", type=_positive, default=900)
    parser.add_argument("--subaperture", type=_positive, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the report as JSON.")
    args = parser.parse_args(argv)
    if args.subaperture % 2 == 0 or args.subaperture > args.elements:
        parser.error("--subaperture must be odd and at most --elements")
    if args.elements < 12:
        parser.error("--elements must be at least 12 for a 10-element kernel")
    console = Console()
    report = run(
        orientations=tuple(args.orientations),
        isotropic=not args.no_isotropic,
        elements=args.elements,
        angle_count=args.angles,
        n_fibers=args.fibers,
        subaperture=args.subaperture,
        seed=args.seed,
        progress=console.log,
    )
    render(console, report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
