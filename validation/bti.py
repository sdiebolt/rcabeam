"""Fiber phantoms and a fast first-order RCA simulator for the BTI comparison (``validation.bti_compare``).

Phantoms hold straight fibers parallel to the probe surface, or isotropic speckle. Each scatterer adds a
Gaussian-envelope echo at its plane-wave transmit plus closest-point receive delay, the model of
``rcabeam.sim.simulate_point``: infinite line elements, no attenuation or directivity. The probe is a
64 + 64 RCA at 0.2 mm pitch and 6 MHz by default.
"""

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcabeam.sim import RCAGeometry

CENTER_HZ = 6e6
SOUND_SPEED = 1540.0
PITCH_M = 0.2e-3
SIGMA_T = 0.15e-6  # Gaussian envelope of the pulse.
T_START = 6e-6
SAMPLES = 260
NOISE = 0.05  # White noise RMS relative to the channel RMS, independent for RC and CR.
Z_RANGE = (6.8e-3, 8.2e-3)
HALF_WINDOW = 10  # Depth samples on either side of the kernel centre.


def probe(elements: int) -> RCAGeometry:
    """Square RCA with ``elements`` + ``elements`` lines, full receive aperture."""
    positions = (np.arange(elements) - (elements - 1) / 2) * PITCH_M
    return RCAGeometry(positions, positions, c=SOUND_SPEED, fs=4 * CENTER_HZ, f_demod=CENTER_HZ, fnumber=None)


def depth_window(depth: float, geom: RCAGeometry) -> NDArray[np.float64]:
    """Kernel depths: ``HALF_WINDOW`` samples on either side of ``depth``."""
    return depth + np.arange(-HALF_WINDOW, HALF_WINDOW + 1) * geom.c / (2 * geom.fs)


def central_kernel(elements: int, kernel: int) -> NDArray[np.intp]:
    """Indices of the ``kernel`` elements at the centre of an aperture of ``elements``."""
    first = elements // 2 - kernel // 2
    return np.arange(first, first + kernel)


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
