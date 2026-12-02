"""Check Cross-BTI and FMAS-BTI fiber orientations on simulated fiber phantoms.

Each phantom holds straight fibers parallel to the probe surface at one in-plane orientation (or
isotropic speckle as a control). Its RC and CR channel data are simulated with point scatterers,
and the coherence map of a central kernel gives a fiber direction and a 2-D fractional anisotropy
(``rcabeam.bti.tensor_orientation``), scored against the true orientation.

The defaults follow the single-phantom example of rca-ultrafast: a 64 + 64 array at 0.2 mm
pitch, 6 MHz, 16 + 16 plane waves over +-15 degrees, fibers at 6.8-8.2 mm, a 10 x 10 element kernel
with a 21-sample depth window at 7.5 mm and 25-element sub-apertures. This checks the estimators
against the simulated truth only; ``validation/bti_compare.py`` compares them with the published
alternatives, using this module's phantoms and simulator (which also covers the RR and CC
acquisitions and a linear probe).

The simulator is first order: each scatterer adds a Gaussian-envelope echo at its plane-wave
transmit plus closest-point receive delay, the model of ``rcabeam.sim.simulate_point``. Line elements
are infinite, there is no attenuation or directivity, and the beamformer shares the delay model, so
the errors are best-case.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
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


Orientation = float | Sequence[float] | Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike] | None


def _lateral_points(
    rng: np.random.Generator, count: int, z_range: tuple[float, float], half: float, disk: bool
) -> NDArray[np.float64]:
    """``count`` uniform ``(x, z, y)`` points in a square slab, or a disk of radius ``half``."""
    if not disk:
        return np.column_stack(
            [rng.uniform(-half, half, count), rng.uniform(*z_range, count), rng.uniform(-half, half, count)]
        )
    radius = half * np.sqrt(rng.uniform(0, 1, count))
    azimuth = rng.uniform(0, 2 * np.pi, count)
    return np.column_stack([radius * np.cos(azimuth), rng.uniform(*z_range, count), radius * np.sin(azimuth)])


def fiber_phantom(
    theta_deg: Orientation,
    extent_m: float,
    z_range: tuple[float, float],
    *,
    n_fibers: int,
    rng: np.random.Generator,
    fiber_length: float = 1.5e-3,
    wavelength: float = SOUND_SPEED / CENTER_HZ,
    disk: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scatterer positions ``(S, 3)`` as ``(x, z, y)`` and amplitudes ``(S,)`` in a slab.

    Fibers are straight segments in the (x, y) plane, with scatterers every quarter wavelength (25%
    jitter) and one random amplitude per fiber, varied by 20% per scatterer. Their direction in
    degrees from x is ``theta_deg`` when it is a number, drawn uniformly per fiber from it when it is a
    sequence (crossing fibers), or ``theta_deg(x, y)`` at each fiber centre when it is callable
    (laterally varying orientation). ``theta_deg=None`` gives isotropic speckle with the same
    scatterer count. The slab is a square of side ``extent_m``, or with ``disk`` a disk of that
    diameter, whose support does not change when the probe rotates.
    """
    half = extent_m / 2
    spacing = wavelength / 4
    per_fiber = round(fiber_length / spacing)
    if theta_deg is None:
        count = n_fibers * per_fiber
        return _lateral_points(rng, count, z_range, half, disk), rng.standard_normal(count)
    centres = _lateral_points(rng, n_fibers, z_range, half, disk)
    if callable(theta_deg):
        directions = np.broadcast_to(np.asarray(theta_deg(centres[:, 0], centres[:, 2]), float), (n_fibers,))
    elif np.ndim(theta_deg) == 1:
        directions = rng.choice(np.asarray(theta_deg, float), n_fibers)
    else:
        directions = np.full(n_fibers, float(cast(float, theta_deg)))
    offsets = (np.arange(per_fiber) - (per_fiber - 1) / 2) * spacing
    offsets = offsets[None, :] + rng.uniform(-0.25, 0.25, (n_fibers, per_fiber)) * spacing
    angle = np.deg2rad(directions)[:, None]
    positions = np.stack(
        [
            centres[:, :1] + offsets * np.cos(angle),
            np.repeat(centres[:, 1:2], per_fiber, axis=1),
            centres[:, 2:] + offsets * np.sin(angle),
        ],
        axis=-1,
    ).reshape(-1, 3)
    amplitudes = (rng.standard_normal((n_fibers, 1)) * (1 + 0.2 * rng.standard_normal((n_fibers, per_fiber)))).ravel()
    if disk:
        inside = np.hypot(positions[:, 0], positions[:, 2]) <= half
    else:
        inside = (np.abs(positions[:, 0]) <= half) & (np.abs(positions[:, 2]) <= half)
    return positions[inside], amplitudes[inside]


CONFIGS = ("RC", "CR", "RR", "CC")


def config_axes(config: str) -> tuple[int, int, str]:
    """Columns of ``(x, z, y)`` used by one acquisition, and the element set that receives.

    Returns ``(transmit, receive, elements)``: the coordinate along which the plane waves are
    steered, the coordinate the receive lines are spaced along, and ``"x_el"`` or ``"y_el"``. Rows
    are lines along x at ``y = y_el``, columns lines along y at ``x = x_el``. RC: rows transmit
    (steered in y), columns receive. CR: the reverse. RR and CC transmit and receive with the same
    lines, like a linear probe without elevation focusing (the rotated-probe acquisitions of Pham et
    al., UMB 2026).
    """
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {list(CONFIGS)}, not {config!r}")
    x, y = 0, 2
    return {"RC": (y, x, "x_el"), "CR": (x, y, "y_el"), "RR": (y, y, "y_el"), "CC": (x, x, "x_el")}[config]


def _render(
    transmit: NDArray[np.float64],
    receive: NDArray[np.float64],
    weights: NDArray[np.float64],
    samples: int,
    t_start: float,
    fs: float,
    f_demod: float,
    sigma_t: float,
    oversample: int,
) -> NDArray[np.complex64]:
    """Binned first-order rendering of echoes with transmit ``(M, S)`` and receive ``(E, S)`` delays.

    Each echo, ``weights * exp(-2i pi f_demod tau)``, is deposited on a grid ``oversample`` times finer
    than the IQ rate, split between its two nearest points, and the grid is convolved once with the
    Gaussian envelope and decimated. ``weights`` is ``(S,)`` or ``(E, S)``.
    """
    fine_rate = fs * oversample
    half = int(np.ceil(4 * sigma_t * fine_rate))
    pulse = np.exp(-((np.arange(-half, half + 1) / fine_rate / sigma_t) ** 2))
    fine = samples * oversample + 2 * half  # Fine index j is the time t_start + (j - half) / fine_rate.
    elements = receive.shape[0]
    out = np.zeros((samples, elements, transmit.shape[0]), np.complex64)
    rows = (np.arange(elements) * fine)[:, None]
    for m in range(transmit.shape[0]):
        tau = transmit[m : m + 1] + receive
        index = (tau - t_start) * fine_rate + half
        lower = np.floor(index)
        weight = index - lower
        lower = lower.astype(np.int64)
        echo = weights * np.exp(-2j * np.pi * f_demod * tau)
        echo *= (lower >= 0) & (lower < fine - 1)
        flat = (rows + np.clip(lower, 0, fine - 2)).ravel()
        grid = np.zeros(elements * fine, np.complex128)
        for shift, share in ((0, 1 - weight), (1, weight)):
            values = (echo * share).ravel()
            grid += np.bincount(flat + shift, values.real, grid.size) + 1j * np.bincount(
                flat + shift, values.imag, grid.size
            )
        windows = np.lib.stride_tricks.sliding_window_view(grid.reshape(elements, fine), 2 * half + 1, axis=-1)
        out[:, :, m] = (windows[:, ::oversample][:, :samples] @ pulse).T
    return out


def add_noise(out: NDArray[np.complex64], noise: float, rng: np.random.Generator | None) -> NDArray[np.complex64]:
    """Add white complex noise with RMS ``noise`` relative to the RMS of ``out``, in place."""
    if noise:
        rng = rng or np.random.default_rng()
        scale = noise * np.sqrt(np.mean(np.abs(out) ** 2) / 2)
        out += (scale * (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape))).astype(np.complex64)
    return out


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
    """RC, CR, RR or CC channel IQ ``(samples, channels, angles)`` of many point scatterers.

    Same model as summing ``rcabeam.sim.simulate_point`` with ``sigma_t`` over the scatterers
    (steered plane wave in transmit, closest-point distance to the line element in receive), but each
    echo is binned on a grid ``oversample`` times finer than the IQ rate and convolved once with the
    pulse. The relative error is about 2e-4 at ``oversample=8``. ``noise`` adds white complex noise
    with that RMS relative to the signal RMS. See ``config_axes`` for the four configurations.
    """
    transmit_axis, receive_axis, element_set = config_axes(config)
    points = np.asarray(positions, dtype=np.float64)
    z = points[:, 1]
    elements = np.asarray(getattr(geom, element_set), dtype=np.float64)
    transmit = np.stack([z * np.cos(theta) + points[:, transmit_axis] * np.sin(theta) for theta in angles]) / geom.c
    receive = np.sqrt(z[None, :] ** 2 + (points[None, :, receive_axis] - elements[:, None]) ** 2) / geom.c
    weights = np.asarray(amplitudes, dtype=np.float64)
    out = _render(transmit, receive, weights, samples, t_start, geom.fs, geom.f_demod, sigma_t, oversample)
    return add_noise(out, noise, rng)


def simulate_linear(
    positions: NDArray[np.floating],
    amplitudes: NDArray[np.floating],
    elements: NDArray[np.floating],
    angles: NDArray[np.floating],
    samples: int,
    t_start: float,
    geom: RCAGeometry,
    *,
    elevation_fwhm: float = 1e-3,
    sigma_t: float = SIGMA_T,
    oversample: int = 8,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.complex64]:
    """Channel IQ ``(samples, elements, angles)`` of a linear probe along x, in the probe frame.

    Point-like elements at ``(elements, 0, 0)``, plane waves steered in (x, z), and the two-way
    elevation beam of a lens focus modelled as the weight ``exp(-4 ln2 y^2 / elevation_fwhm^2)``: the
    rotated linear probe of Guillaumin et al. (2022). ``geom`` supplies ``c``, ``fs`` and ``f_demod``.
    """
    points = np.asarray(positions, dtype=np.float64)
    x, z, y = points[:, 0], points[:, 1], points[:, 2]
    element_x = np.asarray(elements, dtype=np.float64)
    transmit = np.stack([z * np.cos(theta) + x * np.sin(theta) for theta in angles]) / geom.c
    receive = np.sqrt(z[None, :] ** 2 + (x[None, :] - element_x[:, None]) ** 2 + y[None, :] ** 2) / geom.c
    weights = np.asarray(amplitudes, dtype=np.float64) * np.exp(-4 * np.log(2) * y**2 / elevation_fwhm**2)
    out = _render(transmit, receive, weights, samples, t_start, geom.fs, geom.f_demod, sigma_t, oversample)
    return add_noise(out, noise, rng)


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
