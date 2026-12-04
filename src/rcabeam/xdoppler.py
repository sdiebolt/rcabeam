"""XDoppler beamforming for RCA per-angle IQ volumes."""

from __future__ import annotations

from typing import Literal

import numpy as np

from rcabeam.power import _cuda_aperture_pd


def compound_rc_cr(iq: np.ndarray, rc_idx: np.ndarray, cr_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coherently compound RC and CR apertures separately.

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
    s_rc
        RC compounded signal with shape `(..., n_frames)`.
    s_cr
        CR compounded signal with shape `(..., n_frames)`.
    """
    arr = np.asarray(iq)
    return arr[..., rc_idx, :].sum(axis=-2), arr[..., cr_idx, :].sum(axis=-2)


def xdoppler_signal(iq: np.ndarray, rc_idx: np.ndarray, cr_idx: np.ndarray) -> np.ndarray:
    """Compute the XDoppler slow-time cross-aperture signal.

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
        Cross-aperture signal `s_rc * conj(s_cr)` with shape `(..., n_frames)`.
    """
    s_rc, s_cr = compound_rc_cr(iq, rc_idx, cr_idx)
    return s_rc * np.conj(s_cr)


def xdoppler_pd(
    iq: np.ndarray,
    rc_idx: np.ndarray,
    cr_idx: np.ndarray,
    *,
    output: Literal["abs", "real", "complex"] = "abs",
    use_cuda: bool = True,
) -> np.ndarray:
    """Compute XDoppler power Doppler.

    Parameters
    ----------
    iq
        Complex IQ data with shape `(..., n_angles, n_frames)`.
    rc_idx
        Indices of row-transmit / column-receive angles.
    cr_idx
        Indices of column-transmit / row-receive angles.
    output
        `abs` returns `abs(mean(signal))`, `real` returns `real(mean(signal))`,
        and `complex` returns the complex mean.
    use_cuda
        Use CUDA for contiguous RC/CR angle ranges and `output="abs"`.

    Returns
    -------
    np.ndarray
        XDoppler PD volume with shape `(...)`.
    """
    angle_numbers = np.arange(np.shape(iq)[-2])
    rc_idx, cr_idx = angle_numbers[rc_idx], angle_numbers[cr_idx]
    if use_cuda and output == "abs":
        pd = _cuda_aperture_pd("xdoppler_pd", iq, rc_idx, cr_idx)
        if pd is not None:
            return pd
    sx = np.mean(xdoppler_signal(iq, rc_idx, cr_idx), axis=-1)
    if output == "abs":
        return np.abs(sx)
    if output == "real":
        return sx.real
    if output == "complex":
        return sx
    raise ValueError("output must be 'abs', 'real', or 'complex'")
