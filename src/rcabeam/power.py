"""Power Doppler helpers shared by RCA beamformers."""

from __future__ import annotations

import numpy as np

from rcabeam.sim import _cuda_function


def power_doppler(signal: np.ndarray) -> np.ndarray:
    """Compute power Doppler from beamformed slow-time IQ.

    Parameters
    ----------
    signal
        Beamformed complex IQ with shape `(..., n_frames)`.

    Returns
    -------
    np.ndarray
        Mean power over slow time with shape `(...)`.
    """
    return np.mean(np.abs(signal) ** 2, axis=-1)


def _contiguous_span(indices: np.ndarray) -> tuple[int, int] | None:
    """Return ``(start, count)`` if the indices are consecutive and increasing, else None."""
    idx = np.asarray(indices)
    if idx.size == 0:
        return None
    start = int(idx[0])
    if np.array_equal(idx, np.arange(start, start + idx.size)):
        return start, int(idx.size)
    return None


def _cuda_aperture_pd(kernel_name: str, iq: np.ndarray, rc_idx: np.ndarray, cr_idx: np.ndarray) -> np.ndarray | None:
    """Run a CUDA RC/CR power kernel on per-angle IQ, or return None if it cannot run.

    The kernels take each aperture's angles as one consecutive range.
    """
    rc_span, cr_span = _contiguous_span(rc_idx), _contiguous_span(cr_idx)
    if rc_span is None or cr_span is None:
        return None
    kernel = _cuda_function(kernel_name)
    if kernel is None:
        return None
    arr = np.ascontiguousarray(iq, dtype=np.complex64)
    flat = arr.reshape((-1, arr.shape[-2], arr.shape[-1]))
    out = np.empty(flat.shape[0], dtype=np.float32)
    kernel(flat, out, *rc_span, *cr_span)
    return out.reshape(arr.shape[:-2])
