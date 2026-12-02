"""Beamform a simulated point scatterer with rcabeam: the shortest complete use of the library.

Run it with ``uv run --no-sync python -m examples.quickstart``; it needs a CUDA GPU.
"""

import numpy as np

from rcabeam import RCAGeometry, ensemble_pd_from_channels, simulate_point

POINT = (0.3e-3, 8e-3, -0.2e-3)  # The scatterer's (x, z, y) in meters; z is the depth.


def main():
    """Simulate one scatterer on a small row-column array and return where OPW puts its peak, in meters (x, z, y)."""
    elements = (np.arange(32) - 15.5) * 0.11e-3
    geom = RCAGeometry(x_el=elements, y_el=elements, fs=15e6, f_demod=15e6, fnumber=1)
    angles = np.deg2rad(np.linspace(-8, 8, 8))
    t_start, samples = 8e-6, 100

    # Channel data are complex64 arrays shaped (samples, channels, angles, frames): the row-transmit/column-receive
    # data (RC) and the column-transmit/row-receive data (CR).
    rc, cr = (
        simulate_point(geom, angles, POINT, samples, t_start, config, bandwidth_hz=12e6)[..., None]
        for config in ("RC", "CR")
    )

    x, z, y = (
        np.linspace(-1e-3, 1e-3, 41),
        np.linspace(7e-3, 9e-3, 41),
        np.linspace(-1e-3, 1e-3, 41),
    )
    power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # Shaped (x, z, y).

    peak = np.unravel_index(power.argmax(), power.shape)
    found = (x[peak[0]], z[peak[1]], y[peak[2]])
    print("true  (x, z, y) mm:", *(f"{v * 1e3:.2f}" for v in POINT))
    print("found (x, z, y) mm:", *(f"{v * 1e3:.2f}" for v in found))
    return found


if __name__ == "__main__":
    main()
