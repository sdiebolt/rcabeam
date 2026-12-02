"""Backscatter tensor imaging (BTI) for row-column arrays: Cross-BTI and FMAS-BTI.

BTI (Papadacci et al., IEEE TUFFC 2014) infers the local orientation of fibrous tissue from the
spatial coherence of its echoes, which decays more slowly along the fibers than across them. A
row-column array has no 2-D receive aperture, so both estimators here correlate its two orthogonal
1-D apertures: every RC column (receiving at ``x_el[n]``) with every CR row (receiving at
``y_el[n']``). At a voxel on the element grid, ``(x_el[n_v], y_el[n'_v])``, the column acts as a
virtual element at ``(x_el[n], y_el[n'_v])`` and the row as one at ``(x_el[n_v], y_el[n'])``, so the
pair samples the 2-D coherence at the lag ``(dx, dy) = (n - n_v, n'_v - n')``, in element pitches.

- **Cross-BTI** compounds each delayed channel coherently over angles, as XDoppler does.
- **FMAS-BTI** compounds the signed square root of each angle's delayed channel, as RC-FMAS does;
  its coherence equals the sum over RC x CR angle pairs of ``sgnsqrt(x_RC * conj(x_CR))``.

Both need **sub-apertures**: summing ``subaperture`` adjacent channels partially focuses each
aperture in receive, which removes most of the unlocalized energy from the normalization, at the
price of a coherence map smoothed over ``subaperture`` lags. In the fiber-phantom benchmark of
rca-ultrafast (128 + 128 elements at 0.2 mm, 6 MHz, 41 + 41 plane waves), element-level Cross-BTI had
mean orientation errors of 17-51 degrees, against 3-11 degrees with tuned sub-apertures. The best
size depends on depth and probe (25 elements at 6-9 mm, 61-97 at 30 mm there), so choose it for your
configuration; ``validation/bti.py`` shows how.

``tensor_orientation`` turns a coherence map into a fiber direction and a 2-D fractional anisotropy.

Other RCA-BTI methods: Pham et al. (Ultrasound Med. Biol. 2026) rotate the probe with a motor and
fit an ellipse to the coherence measured in each direction; Chen & Li (IEEE IUS 2026, simulation
only) compound groups of plane waves into a virtual 2-D array per acquisition and merge one component
of each acquisition's coherence ellipse. ``validation/bti_compare.py`` runs both, and a rotated linear
probe, against these estimators.

Conventions follow ``rcabeam.sim``: RC transmits plane waves steered in y and receives on columns
at ``x = x_el``; CR the reverse. Directions are in degrees from the x axis in the (x, y) plane,
modulo 180. The estimators need the whole receive aperture: build ``geom`` with ``fnumber=None``,
as the benchmark did, otherwise channels outside the dynamic aperture count as zero coherence.
Validated on simulated fiber phantoms only.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rcabeam.fmas import signed_sqrt
from rcabeam.sim import Interpolation, RCAGeometry, _delay_numpy, check_interpolation, delay_rca_channel_data

BtiMethod = Literal["cross", "fmas"]
METHODS: tuple[BtiMethod, ...] = ("cross", "fmas")


def _element_indices(indices: ArrayLike, count: int, name: str) -> NDArray[np.intp]:
    """Validate a nonempty vector of element indices within ``[0, count)``."""
    values = np.asarray(indices)
    if values.ndim != 1 or values.size == 0 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must be a nonempty vector of integer element indices")
    if values.min() < 0 or values.max() >= count:
        raise ValueError(f"{name} must lie in [0, {count})")
    return values.astype(np.intp)


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}, not {method!r}")


def kernel_grid(
    geom: RCAGeometry, x_index: ArrayLike, y_index: ArrayLike, depths: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the ``(x, z, y)`` grid of a BTI kernel whose lateral positions sit on the elements.

    Parameters
    ----------
    geom
        RCA geometry.
    x_index, y_index
        Indices into ``geom.x_el`` (RC columns) and ``geom.y_el`` (CR rows) of the kernel's
        lateral positions. The coherence of all ``len(x_index) * len(y_index)`` positions is
        averaged into one map.
    depths
        Depth samples of the kernel in meters, for example a window of samples at ``c / (2 fs)``.

    Returns
    -------
    tuple of np.ndarray
        Coordinate vectors ``(x, z, y)`` in meters, as taken by ``compound_channels``.

    Raises
    ------
    ValueError
        Indices are out of range or depths are not a nonempty vector of finite positive values.
    """
    xi = _element_indices(x_index, len(geom.x_el), "x_index")
    yi = _element_indices(y_index, len(geom.y_el), "y_index")
    z = np.asarray(depths, dtype=np.float64)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError("depths must be a nonempty vector of finite positive depths")
    return np.asarray(geom.x_el, dtype=np.float64)[xi], z, np.asarray(geom.y_el, dtype=np.float64)[yi]


def compound_channels(
    iq_ch: NDArray[np.complexfloating],
    angles: NDArray[np.floating],
    t_start: float | NDArray[np.floating],
    grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
    geom: RCAGeometry,
    config: Literal["RC", "CR"],
    *,
    method: BtiMethod = "fmas",
    interpolation: Interpolation = "linear",
    use_cuda: bool = True,
) -> NDArray[np.complex64]:
    """Delay one aperture's channels to a grid and compound each channel over angles.

    Parameters
    ----------
    iq_ch
        Channel IQ data, ``(samples, channels, angles)`` or ``(samples, channels, angles, frames)``.
    angles
        Plane-wave steering angles in radians.
    t_start
        First sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors ``(x, z, y)`` in meters, usually from ``kernel_grid``.
    geom
        RCA geometry; use ``fnumber=None`` for BTI.
    config
        ``"RC"`` or ``"CR"``.
    method
        ``"cross"`` sums each channel's delayed samples over angles; ``"fmas"`` sums their signed
        square roots.
    interpolation
        Fast-time interpolation, as in ``rcabeam.sim``.
    use_cuda
        Use the CUDA delay kernel for ``"cross"`` on a single frame with linear interpolation.

    Returns
    -------
    np.ndarray
        Compounded channels ``(nx, nz, ny, channels)``, with a trailing frame axis when the input
        has one.

    Raises
    ------
    ValueError
        Unknown method or interpolation, or dimensions that do not match the geometry.
    """
    _check_method(method)
    check_interpolation(interpolation)
    iq = np.asarray(iq_ch)
    if iq.ndim not in (3, 4):
        raise ValueError("iq_ch must be (samples, channels, angles) or (samples, channels, angles, frames)")
    if method == "cross" and iq.ndim == 3:
        # Same delays as the beamformers, on the GPU when the extension is available.
        return delay_rca_channel_data(
            iq, angles, t_start, grid, geom, config, use_cuda=use_cuda, interpolation=interpolation
        )[0]
    transform = signed_sqrt if method == "fmas" else None
    channels, _, _ = _delay_numpy(
        iq,
        angles,
        t_start,
        grid,
        geom,
        config,
        channels_out=True,
        interpolation=interpolation,
        channel_transform=transform,
    )
    return channels


def _lateral_major(channels: NDArray[np.complexfloating]) -> NDArray[np.complex128]:
    """Reorder ``(nx, nz, ny, N[, frames])`` to ``(nx * ny, nz * frames, N)`` in complex128."""
    moved = np.moveaxis(np.moveaxis(channels, 3, -1), 2, 1)
    return moved.reshape(moved.shape[0] * moved.shape[1], -1, moved.shape[-1]).astype(np.complex128)


def _box_sum(values: NDArray[np.complex128], size: int) -> NDArray[np.complex128]:
    """Sliding sums of ``size`` adjacent channels along the last axis."""
    padded = np.concatenate([np.zeros_like(values[..., :1]), values], axis=-1)
    cumulative = np.cumsum(padded, axis=-1)
    return cumulative[..., size:] - cumulative[..., :-size]


def cross_coherence(
    rc: NDArray[np.complexfloating],
    cr: NDArray[np.complexfloating],
    x_index: ArrayLike,
    y_index: ArrayLike,
    *,
    subaperture: int,
) -> tuple[NDArray[np.complex128], NDArray[np.intp]]:
    """Cross-coherence of compounded RC columns and CR rows on the 2-D lag plane.

    For each lateral position, the normalized correlation over depth samples (and frames) of every
    RC sub-aperture with every CR sub-aperture is placed at its lag ``(dx, dy) = (n - n_v, n'_v - n')``,
    with ``n`` and ``n'`` the sub-aperture centres. Lags shared by several positions are averaged,
    and the map is divided by its value at lag 0, which fixes its phase and amplitude.

    Parameters
    ----------
    rc, cr
        Compounded RC and CR channels from ``compound_channels`` on the same kernel grid,
        ``(nx, nz, ny, channels)`` with an optional trailing frame axis.
    x_index, y_index
        The element indices of the kernel's lateral positions, as given to ``kernel_grid``.
    subaperture
        Odd number of adjacent channels summed before correlating. 1 is element level.

    Returns
    -------
    coherence
        Complex map ``(2D + 1, 2D + 1)`` indexed by ``(dx, dy)``, with ``D`` the larger channel
        count minus one. Lags no pair reaches are NaN.
    lags
        Lag values ``-D..D`` in element pitches, shared by both axes.

    Raises
    ------
    ValueError
        Shapes or indices do not match, the sub-aperture is invalid, or no lateral position
        reaches lag 0 (the sub-aperture is too large for positions this close to the edge).
    """
    a_in, b_in = np.asarray(rc), np.asarray(cr)
    if a_in.ndim not in (4, 5) or b_in.ndim != a_in.ndim:
        raise ValueError("rc and cr must both be (nx, nz, ny, channels) or both have a trailing frame axis")
    if a_in.shape[:3] != b_in.shape[:3] or a_in.shape[4:] != b_in.shape[4:]:
        raise ValueError("rc and cr must share the kernel grid and frame count")
    nx, _, ny, n_rc = a_in.shape[:4]
    n_cr = b_in.shape[3]
    xi = _element_indices(x_index, n_rc, "x_index")
    yi = _element_indices(y_index, n_cr, "y_index")
    if len(xi) != nx or len(yi) != ny:
        raise ValueError("x_index and y_index must match the kernel grid's x and y sizes")
    if isinstance(subaperture, bool) or not isinstance(subaperture, int | np.integer):
        raise ValueError("subaperture must be an integer")
    if subaperture < 1 or subaperture % 2 == 0 or subaperture > min(n_rc, n_cr):
        raise ValueError("subaperture must be odd, positive and at most the channel count")
    size = int(subaperture)
    half = (size - 1) // 2
    span = max(n_rc, n_cr) - 1
    a, b = _lateral_major(a_in), _lateral_major(b_in)
    if size > 1:
        a, b = _box_sum(a, size), _box_sum(b, size)
    numerator = np.einsum("lkn,lkm->lnm", a, b.conj())
    energy_a, energy_b = np.sum(np.abs(a) ** 2, axis=1), np.sum(np.abs(b) ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pair = numerator / np.sqrt(energy_a[:, :, None] * energy_b[:, None, :])
    pair[~np.isfinite(pair)] = 0
    accumulated = np.zeros((2 * span + 1, 2 * span + 1), np.complex128)
    count = np.zeros(accumulated.shape, np.float64)
    columns, rows = np.arange(a.shape[2]), np.arange(b.shape[2])
    for position, (n_v, n_v_prime) in enumerate(zip(np.repeat(xi, ny), np.tile(yi, nx), strict=True)):
        cells = np.ix_(span + columns + half - n_v, span + n_v_prime - (rows + half))
        accumulated[cells] += pair[position]
        count[cells] += 1
    if count[span, span] == 0:
        raise ValueError("No lateral position reaches lag 0; use a smaller sub-aperture or move the kernel inward")
    with np.errstate(invalid="ignore", divide="ignore"):
        coherence = accumulated / count
        coherence = coherence / coherence[span, span]
    coherence[count == 0] = np.nan
    return coherence, np.arange(-span, span + 1)


def bti_coherence(
    rc_ch: NDArray[np.complexfloating],
    cr_ch: NDArray[np.complexfloating],
    angles: NDArray[np.floating],
    t_start: float | NDArray[np.floating],
    geom: RCAGeometry,
    x_index: ArrayLike,
    y_index: ArrayLike,
    depths: ArrayLike,
    *,
    subaperture: int,
    method: BtiMethod = "fmas",
    interpolation: Interpolation = "linear",
    use_cuda: bool = True,
) -> tuple[NDArray[np.complex128], NDArray[np.intp]]:
    """Cross-BTI or FMAS-BTI coherence map of one kernel, from raw RC and CR channel data.

    Parameters
    ----------
    rc_ch, cr_ch
        RC and CR channel IQ data, ``(samples, channels, angles)`` with an optional frame axis.
    angles
        Steering angles in radians, shared by RC and CR.
    t_start
        First sample time in seconds, scalar or one value per angle.
    geom
        RCA geometry; use ``fnumber=None``.
    x_index, y_index, depths
        The kernel, as in ``kernel_grid``.
    subaperture
        Odd sub-aperture size in elements; there is no default because the best size depends on
        depth and probe (see the module docstring).
    method
        ``"fmas"`` (FMAS-BTI) or ``"cross"`` (Cross-BTI).
    interpolation, use_cuda
        As in ``compound_channels``.

    Returns
    -------
    coherence, lags
        As returned by ``cross_coherence``.
    """
    _check_method(method)
    grid = kernel_grid(geom, x_index, y_index, depths)
    options = {"method": method, "interpolation": interpolation, "use_cuda": use_cuda}
    rc = compound_channels(rc_ch, angles, t_start, grid, geom, "RC", **options)
    cr = compound_channels(cr_ch, angles, t_start, grid, geom, "CR", **options)
    return cross_coherence(rc, cr, x_index, y_index, subaperture=subaperture)


def tensor_orientation(
    coherence: NDArray[np.complexfloating],
    lags: NDArray[np.integer],
    *,
    r_max: float = 16,
    r_min: float = 1,
) -> tuple[float, float]:
    """Fiber direction and 2-D fractional anisotropy from the second moments of a coherence map.

    The coherence tensor is ``T = sum w(l) l l^T / sum w(l)`` over lags with
    ``r_min <= |l| <= r_max``, weighted by ``w = max(Re R, 0)``. Its principal eigenvector is the
    fiber direction and ``FA = (l1 - l2) / (l1 + l2)``. A sub-aperture box sum adds an isotropic
    covariance to the map, which does not rotate the eigenvectors, so this estimator is unbiased
    by the sub-aperture smoothing. NaN lags get zero weight. The rca-ultrafast benchmark used
    ``r_max = min(20, N // 2 - (subaperture - 1) // 2 - 1)`` for ``N`` elements per aperture.

    Parameters
    ----------
    coherence
        Square coherence map from ``cross_coherence``.
    lags
        Its lag values.
    r_max, r_min
        Radii of the lag annulus, in element pitches.

    Returns
    -------
    theta_deg
        Fiber direction in degrees from the x axis, in ``[0, 180)``; NaN without positive weight.
    fa
        2-D fractional anisotropy in ``[0, 1]``; NaN without positive weight.

    Raises
    ------
    ValueError
        The map is not square, does not match ``lags``, or the radii are invalid.
    """
    values = np.asarray(coherence)
    lag_values = np.asarray(lags)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or lag_values.shape != (values.shape[0],):
        raise ValueError("coherence must be a square map matching lags")
    if not (np.isfinite(r_min) and np.isfinite(r_max)) or r_min < 0 or r_max < r_min:
        raise ValueError("Require finite radii with 0 <= r_min <= r_max")
    dx, dy = np.meshgrid(lag_values, lag_values, indexing="ij")
    radius = np.hypot(dx, dy)
    weight = np.real(values).astype(np.float64)
    weight[~np.isfinite(weight)] = 0
    weight = np.clip(weight, 0, None)
    weight[(radius > r_max) | (radius < r_min)] = 0
    total = weight.sum()
    if total == 0:
        return float("nan"), float("nan")
    tensor = np.array(
        [[np.sum(weight * dx * dx), np.sum(weight * dx * dy)], [np.sum(weight * dx * dy), np.sum(weight * dy * dy)]]
    )
    eigenvalues, vectors = np.linalg.eigh(tensor / total)
    principal = vectors[:, 1]
    theta = float(np.rad2deg(np.arctan2(principal[1], principal[0])) % 180)
    fa = float((eigenvalues[1] - eigenvalues[0]) / (eigenvalues[1] + eigenvalues[0]))
    return theta, fa
