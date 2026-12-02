"""Axial velocity from the slow-time phase of beamformed IQ.

`kasai_velocity` is the lag-1 autocorrelation estimator. `xdoppler_velocity` is the cross-correlation estimator of
Leroy et al., "Revisiting XDoppler estimator for high spatiotemporal resolution volumetric axial velocity measurement
using row-column arrays", Ultrasonics 166 (2026) 108126, https://doi.org/10.1016/j.ultras.2026.108126.

Both follow rcabeam's IQ convention, in which an echo from depth ``z`` carries the phase ``exp(-j 2 pi f0 (2 z / c))``,
so a scatterer moving away from the probe makes the phase fall. The paper writes its formulas with the opposite sign
of the exponent; the estimators below use the conjugate products that give a positive velocity for motion away.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SOUND_SPEED = 1540.0


def nyquist_velocity(volume_period: float, f0: float, *, estimator: str = "kasai", c: float = SOUND_SPEED) -> float:
    """Largest unambiguous axial velocity in m/s of an estimator.

    Parameters
    ----------
    volume_period
        Time between two volumes, in seconds: the interval over which one lag of the Kasai estimator integrates.
    f0
        Center frequency in Hz.
    estimator
        `kasai` (c / 4 f0 T) or `xdoppler` (c / 2 f0 T: each of its two lags covers half the volume period).
    c
        Speed of sound in m/s.

    Returns
    -------
    float
        Nyquist velocity in m/s.
    """
    if estimator not in ("kasai", "xdoppler"):
        raise ValueError("estimator must be 'kasai' or 'xdoppler'")
    return c / ((4 if estimator == "kasai" else 2) * f0 * volume_period)


def _box_mean(values: NDArray, size: int, axes: tuple[int, ...]) -> NDArray:
    """Mean over a cube of side ``size`` along ``axes``; the edges repeat the nearest value."""
    if size == 1:
        return values
    before = size // 2
    after = size - 1 - before
    for axis in axes:
        pads = [(0, 0)] * values.ndim
        pads[axis] = (before, after)
        padded = np.pad(values, pads, mode="edge")
        cumulative = np.cumsum(padded, axis=axis, dtype=np.complex128 if np.iscomplexobj(values) else np.float64)
        upper = np.take(cumulative, np.arange(size - 1, padded.shape[axis]), axis=axis)
        lower = np.concatenate(
            [
                np.zeros_like(np.take(cumulative, [0], axis=axis)),
                np.take(cumulative, np.arange(0, padded.shape[axis] - size), axis=axis),
            ],
            axis=axis,
        )
        values = (upper - lower) / size
    return values


def kasai_velocity(
    iq: NDArray[np.complexfloating], volume_period: float, f0: float, *, c: float = SOUND_SPEED
) -> NDArray[np.floating]:
    """Axial velocity in m/s, positive away from the probe, from the lag-1 autocorrelation over the last axis.

    Parameters
    ----------
    iq
        Complex slow-time signals shaped `(..., frames)`.
    volume_period
        Time between frames, in seconds.
    f0
        Center frequency in Hz.
    c
        Speed of sound in m/s.

    Returns
    -------
    np.ndarray
        Axial velocity in m/s, shaped `(...)`.
    """
    iq = np.asarray(iq)
    lag1 = np.sum(iq[..., 1:] * np.conj(iq[..., :-1]), axis=-1)
    return -c * np.angle(lag1) / (4 * np.pi * f0 * volume_period)


def xdoppler_velocity(
    rc: NDArray[np.complexfloating],
    cr: NDArray[np.complexfloating],
    volume_period: float,
    f0: float,
    *,
    window: int = 1,
    c: float = SOUND_SPEED,
) -> NDArray[np.floating]:
    """Axial velocity in m/s, positive away from the probe, from the cross-correlation of orthogonal apertures.

    The row-transmit (RC) and column-transmit (CR) sub-volumes are acquired half a volume period apart, so a single
    cross-correlation carries a phase offset that depends on the voxel and hides the Doppler shift. The two half-lags
    ``CR(i) RC(i)*`` and ``RC(i + 1) CR(i)*`` have opposite offsets, so adding their phases cancels it.

    Parameters
    ----------
    rc, cr
        Complex slow-time signals of the separately compounded apertures, shaped `(..., frames)`: ``rc[..., i]`` is
        acquired at ``i * volume_period`` and ``cr[..., i]`` half a period later. Filter clutter from each aperture
        before calling.
    volume_period
        Time between two volumes of the same aperture, in seconds.
    f0
        Center frequency in Hz.
    window
        Side, in voxels, of the cube over which the correlations are averaged before taking the phase (the paper
        uses 3). It applies to the leading three axes, which must be the spatial ones.
    c
        Speed of sound in m/s.

    Returns
    -------
    np.ndarray
        Axial velocity in m/s, shaped `(...)`.
    """
    rc, cr = np.asarray(rc), np.asarray(cr)
    if rc.shape != cr.shape or rc.shape[-1] < 2:
        raise ValueError("rc and cr must have the same shape with at least two frames")
    if window < 1:
        raise ValueError("window must be at least 1")
    first = np.sum(cr * np.conj(rc), axis=-1)
    second = np.sum(rc[..., 1:] * np.conj(cr[..., :-1]), axis=-1)
    if window > 1:
        spatial = tuple(range(min(3, first.ndim)))
        first, second = (_box_mean(v, window, spatial) for v in (first, second))
    return -c * (np.angle(first) + np.angle(second)) / (4 * np.pi * f0 * volume_period)
