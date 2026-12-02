"""Global temporal SVD clutter filtering: direct and Gram-EVD NumPy references."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rcabeam.sim import RCAGeometry

Solver = Literal["svd", "gram"]


def _matrix(iq: np.ndarray) -> np.ndarray:
    if not isinstance(iq, np.ndarray) or iq.dtype not in (np.complex64, np.complex128):
        raise ValueError("IQ must be a complex64 or complex128 NumPy array")
    if iq.ndim == 0 or iq.size == 0 or not np.isfinite(iq).all():
        raise ValueError("IQ must be nonempty and finite, with frames on the last axis")
    return iq.reshape(-1, iq.shape[-1])


def _basis(matrix: np.ndarray, method: Solver) -> tuple[np.ndarray, np.ndarray]:
    frames = matrix.shape[-1]
    if method == "svd":
        # A wide matrix needs full V, but a tall matrix must not allocate square U.
        _, singular_values, vh = np.linalg.svd(
            matrix.astype(np.complex128, copy=False), full_matrices=matrix.shape[0] < frames
        )
        singular_values = np.pad(singular_values, (0, frames - len(singular_values)))
        basis = vh.conj().T
    elif method == "gram":
        gram = np.zeros((frames, frames), dtype=np.complex128)
        for start in range(0, len(matrix), 16384):
            block = matrix[start : start + 16384].astype(np.complex128, copy=False)
            gram += block.conj().T @ block
        if not np.isfinite(gram).all():
            raise np.linalg.LinAlgError("Nonfinite Gram matrix; rescale the IQ input")
        eigenvalues, basis = np.linalg.eigh(gram)
        tolerance = 64 * np.finfo(np.float64).eps * frames * np.max(np.abs(eigenvalues))
        if np.any(eigenvalues < -tolerance):
            raise np.linalg.LinAlgError("Gram matrix has significantly negative eigenvalues")
        singular_values = np.sqrt(np.maximum(eigenvalues[::-1], 0))
        basis = basis[:, ::-1]
    else:
        raise ValueError("Method must be 'svd' or 'gram'")
    if not np.isfinite(singular_values).all() or not np.isfinite(basis).all():
        raise np.linalg.LinAlgError("Nonfinite temporal decomposition")
    return singular_values, basis


def temporal_basis(iq: np.ndarray, *, method: Solver = "svd") -> tuple[np.ndarray, np.ndarray]:
    """Return descending singular values and full orthonormal temporal vectors V.

    All axes except the last are flattened into rows. For T frames, the returned
    arrays have shapes (T,) and (T, T), with zero singular values padded when
    there are fewer rows than frames. Vectors are columns, not the rows of V^H.
    No centering or temporal window is applied.

    Both solvers use complex128 working precision. ``svd`` is the direct
    reference; ``gram`` accumulates X^H X in bounded row chunks and uses Hermitian
    EVD. Gram formation squares the condition number and can lose weak modes;
    complex128 accumulation mitigates but does not eliminate this limitation.
    Only roundoff-scale negative eigenvalues are clipped. These are CPU
    references, not full-volume GPU performance implementations.

    Parameters
    ----------
    iq
        Complex IQ with frames on the last axis.
    method
        ``svd`` or ``gram``.

    Returns
    -------
    singular_values
        Descending singular values, shape ``(T,)``.
    basis
        Temporal singular vectors as columns, shape ``(T, T)``.
    """
    return _basis(_matrix(iq), method)


def _rank_interval(frames: int, rank_start: int, rank_stop: int | None) -> tuple[int, int]:
    stop = frames if rank_stop is None else rank_stop
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (rank_start, stop)):
        raise ValueError("Rank bounds must be integers")
    if not 0 <= rank_start <= stop <= frames:
        raise ValueError("Require 0 <= rank_start <= rank_stop <= number of frames")
    return rank_start, stop


def svd_clutter_filter(
    iq: np.ndarray,
    *,
    rank_start: int,
    rank_stop: int | None = None,
    method: Solver = "svd",
) -> np.ndarray:
    """Retain the zero-based temporal singular-vector interval [start, stop).

    ``rank_stop=None`` retains through T; an empty interval returns zero signal.
    There is no automatic cutoff: low indices usually contain tissue but rank
    alone does not establish tissue/blood identity. The returned filtered IQ has
    the original shape/dtype and does not alias or modify the input. Compute PD
    with ``power_doppler`` over the original frame count, not the retained ranks.

    To filter RC and CR coherently with one basis in this reference, stack them
    on a non-temporal axis before calling. Filtering them independently estimates
    two different projectors. Channel-domain and beamformed-domain basis
    estimation are also different filtering methods, not interchangeable results.

    Parameters
    ----------
    iq
        Complex IQ with frames on the last axis.
    rank_start
        First retained singular vector.
    rank_stop
        End of the retained interval, exclusive. ``None`` retains through the last.
    method
        ``svd`` or ``gram``.

    Returns
    -------
    np.ndarray
        Filtered IQ with the shape and dtype of ``iq``.
    """
    matrix = _matrix(iq)
    frames = matrix.shape[-1]
    rank_start, stop = _rank_interval(frames, rank_start, rank_stop)
    if method == "svd":
        u, values, vh = np.linalg.svd(matrix.astype(np.complex128, copy=False), full_matrices=False)
        values[:rank_start] = 0
        values[stop:] = 0
        reconstructed = (u * values) @ vh
    else:
        _, basis = _basis(matrix, method)
        retained = basis[:, rank_start:stop]
        reconstructed = (matrix @ retained) @ retained.conj().T
    filtered = reconstructed.reshape(iq.shape).astype(iq.dtype, copy=False)
    if not np.isfinite(filtered).all():
        raise np.linalg.LinAlgError("Nonfinite filtered IQ; rescale the input")
    return filtered


def fast_time_window(
    grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
    geom: RCAGeometry,
    angles: NDArray[np.floating],
    t_start: float | NDArray[np.floating],
    n_samples: int,
    config: Literal["RC", "CR"],
    *,
    pulse_margin: float | None = None,
) -> slice:
    """Return the fast-time samples of channel data that can contribute to a volume.

    Strong echoes outside the imaged depths, such as a moving layer above the region of
    interest, otherwise take singular components when the temporal basis is estimated
    from channel data and shift the cut-off. Estimate the basis on this window and apply
    the filter to all samples: ``temporal_basis(rc[window])``, then ``apply_temporal_filter``
    in :mod:`rcabeam.gpu_clutter`. For a basis shared by both apertures, window each one
    with its own ``config`` and pass the windows as a tuple.

    Parameters
    ----------
    grid
        Coordinate vectors ``(x, z, y)`` in meters.
    geom
        RCA geometry. Its F-number limits the receive distances.
    angles
        Steering angles in radians.
    t_start
        Scalar or per-angle first sample time in seconds.
    n_samples
        Fast-time samples per channel.
    config
        ``"RC"`` or ``"CR"``.
    pulse_margin
        Extra time on both sides in seconds, three demodulation periods by default.

    Returns
    -------
    slice
        Sample range bounding the plane-wave time of flight over the volume.

    Raises
    ------
    ValueError
        ``config`` is not ``"RC"`` or ``"CR"``.
    """
    if config not in ("RC", "CR"):
        raise ValueError("config must be 'RC' or 'CR'")
    x, z, y = (np.asarray(axis, dtype=float) for axis in grid)
    angles = np.atleast_1d(np.asarray(angles, dtype=float))
    t0 = float(np.min(np.broadcast_to(np.asarray(t_start, dtype=float), angles.shape)))
    # RC transmits steered in y and receives on columns at x; CR is the reverse.
    steered, received, elements = (y, x, geom.x_el) if config == "RC" else (x, y, geom.y_el)
    zmin, zmax = float(z.min()), float(z.max())
    transmit = (
        np.cos(angles)[:, None, None] * np.array([zmin, zmax])[None, None, :]
        + np.sin(angles)[:, None, None] * steered[None, :, None]
    ) / geom.c
    receive_offsets = np.abs(received[:, None] - np.asarray(elements, dtype=float)[None, :])
    if geom.fnumber is not None:
        receive_offsets = receive_offsets[receive_offsets <= zmax / (2 * geom.fnumber)]
    farthest = float(np.max(receive_offsets)) if receive_offsets.size else 0.0
    last_receive = np.sqrt(zmax**2 + farthest**2) / geom.c
    margin = 3 / geom.f_demod if pulse_margin is None else pulse_margin
    start = max(int(np.floor((float(transmit[..., 0].min()) + zmin / geom.c - margin - t0) * geom.fs)), 0)
    stop = min(int(np.ceil((float(transmit[..., 1].max()) + last_receive + margin - t0) * geom.fs)) + 1, n_samples)
    return slice(start, stop)
