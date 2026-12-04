"""Interleaved int16 IQ, as the Verasonics BS sampling modes deliver it.

rcabeam treats the I and Q of a sample as simultaneous. Verasonics BS modes instead
take Q a quarter carrier period after I, so pairing them as ``I - jQ`` assumes the
envelope barely changes over that time; the error grows with bandwidth and is not
corrected. ``validation/spinning_ball`` measures its effect on Doppler images.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def iq_from_int16(raw: NDArray[np.int16]) -> NDArray[np.complex64]:
    """Convert interleaved int16 `(I, Q)` along the last axis to complex64 `I - jQ`.

    NumPy reference of the GPU packer. The sign of Q follows the Verasonics data
    convention, as read by EchoFrame and ORNOT. I and Q are taken as simultaneous.

    Parameters
    ----------
    raw
        Integers shaped `(..., 2)`.

    Returns
    -------
    ndarray
        Complex64 IQ with the shape of `raw` minus its last axis.

    Raises
    ------
    ValueError
        `raw` is not int16 with a trailing axis of 2.
    """
    raw = np.asarray(raw)
    if raw.dtype != np.int16 or raw.ndim < 2 or raw.shape[-1] != 2:
        raise ValueError("Expected int16 data with a trailing (I, Q) axis")
    return (raw[..., 0].astype(np.float32) - 1j * raw[..., 1].astype(np.float32)).astype(np.complex64)
