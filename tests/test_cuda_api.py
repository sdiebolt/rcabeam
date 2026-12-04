"""CUDA binding parity tests against Python reference implementations."""

import numpy as np
import pytest

from rcabeam import (
    RCAGeometry,
    delay_rca_channel_data,
    delay_rca_channels,
    opw,
    opw_numpy,
    rc_fmas_pd,
    simulate_point,
    xdoppler_pd,
)

pytestmark = pytest.mark.cuda_extension

ELEMENTS = (np.arange(10) - 9 / 2) * 0.2e-3
GEOM = RCAGeometry(x_el=ELEMENTS, y_el=ELEMENTS, fs=24e6, f_demod=6e6)
ANGLES = np.deg2rad(np.linspace(-4, 4, 3))
GRID = (np.linspace(-0.4e-3, 0.4e-3, 3), np.linspace(11.8e-3, 12.2e-3, 4), np.linspace(-0.4e-3, 0.4e-3, 3))


def test_opw_matches_numpy(random_iq) -> None:
    iq = random_iq(np.random.default_rng(0), (5, 4, 3, 6, 2))
    np.testing.assert_allclose(opw(iq), opw_numpy(iq), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pd, atol", [(xdoppler_pd, 1e-6), (rc_fmas_pd, 1e-5)])
def test_aperture_power_matches_python(pd, atol, random_iq) -> None:
    iq = random_iq(np.random.default_rng(10), (3, 2, 4, 8, 5))
    rc_idx, cr_idx = np.arange(4), np.arange(4, 8)
    np.testing.assert_allclose(pd(iq, rc_idx, cr_idx), pd(iq, rc_idx, cr_idx, use_cuda=False), rtol=1e-5, atol=atol)


@pytest.mark.parametrize("config", ["RC", "CR"])
@pytest.mark.parametrize("delay", [delay_rca_channels, delay_rca_channel_data])
def test_delay_matches_python(delay, config) -> None:
    ch = simulate_point(GEOM, ANGLES, (0.0, 12e-3, 0.0), 320, 8e-6, config)
    got, expected = (delay(ch, ANGLES, 8e-6, GRID, GEOM, config, use_cuda=use_cuda) for use_cuda in (True, False))
    if delay is delay_rca_channels:
        got, expected = (got,), (expected,)
    for actual, desired in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, desired, rtol=1e-4, atol=1e-4)
