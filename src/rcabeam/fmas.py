"""RC-FMAS beamforming for RCA per-angle IQ volumes."""

from __future__ import annotations

import numpy as np

from rcabeam.power import _cuda_aperture_pd, power_doppler


def signed_sqrt(x: np.ndarray) -> np.ndarray:
    """Compute the complex signed square root `x / sqrt(abs(x))`.

    Parameters
    ----------
    x
        Complex input array.

    Returns
    -------
    np.ndarray
        Signed square root, zero where `x == 0`.
    """
    arr = np.asarray(x)
    mag = np.abs(arr)
    out = np.zeros_like(arr)
    np.divide(arr, np.sqrt(mag), out=out, where=mag > 0, casting="unsafe")
    return out


def rc_fmas(iq: np.ndarray, rc_idx: np.ndarray, cr_idx: np.ndarray) -> np.ndarray:
    """Compute RC-FMAS compounded complex signal.

    Parameters
    ----------
    iq
        Complex IQ data with shape `(..., n_angles, n_frames)`.
    rc_idx
        Indices of row-transmit / column-receive angles.
    cr_idx
        Indices of column-transmit / row-receive angles.

    Returns
    -------
    np.ndarray
        RC-FMAS signal with shape `(..., n_frames)`.
    """
    arr = np.asarray(iq)
    rt = signed_sqrt(arr[..., rc_idx, :]).sum(axis=-2)
    ct = signed_sqrt(arr[..., cr_idx, :]).sum(axis=-2)
    return rt * ct


def rc_fmas_pd(iq: np.ndarray, rc_idx: np.ndarray, cr_idx: np.ndarray, *, use_cuda: bool = True) -> np.ndarray:
    """Compute RC-FMAS power Doppler.

    Parameters
    ----------
    iq
        Complex IQ data with shape `(..., n_angles, n_frames)`.
    rc_idx
        Indices of row-transmit / column-receive angles.
    cr_idx
        Indices of column-transmit / row-receive angles.
    use_cuda
        Use CUDA for contiguous RC/CR angle ranges.

    Returns
    -------
    np.ndarray
        Mean RC-FMAS power over slow time with shape `(...)`.
    """
    angle_numbers = np.arange(np.shape(iq)[-2])
    rc_idx, cr_idx = angle_numbers[rc_idx], angle_numbers[cr_idx]
    if use_cuda:
        pd = _cuda_aperture_pd("rc_fmas_pd", iq, rc_idx, cr_idx)
        if pd is not None:
            return pd
    return power_doppler(rc_fmas(iq, rc_idx, cr_idx))
