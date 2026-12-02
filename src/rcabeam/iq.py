"""Interleaved int16 IQ, as the Verasonics BS sampling modes deliver it.

rcabeam treats the I and Q of each sample as simultaneous, which is what demodulation by
mixing and low-pass filtering produces. Some systems, the Verasonics BS modes among them,
instead output `I` and `Q` from two successive RF samples taken at four times the carrier, so
Q is acquired a quarter carrier period after I (direct quadrature sampling; see the
Verasonics Programming Manual on the sample modes). Pairing them as `I - jQ` assumes the
envelope changes slowly over that quarter period. The error grows with the envelope's
bandwidth, so it is small near the carrier and larger at the edges of a wide band. On the independent Field II
spinning-ball simulation (``validation/spinning_ball``), with the RF bandlimited to the sampled band, three scatterer
seeds gave the following against true demodulation. The velocity is untouched (RMSE 0.35 against 0.36 mm/s). On the
ball alone the frame-reduced maps differ by 3.5% (OPW) to 10% (DMAS), with under 1 dB of contrast lost. With tissue
41 dB above the ball and an SVD clutter filter, the maps differ by 4% to 13% and the contrast falls by about 3 dB,
because the tissue's residual quadrature mismatch no longer cancels in the filter. A 16-tap fractional delay on Q
roughly halves the map difference and recovers about 1 dB of that contrast. Nothing here corrects for it. Without the
bandlimiting, direct sampling also folds in energy outside the sampled band, which cost a further 1-2 dB.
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
