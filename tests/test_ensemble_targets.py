"""Exercise probe frequencies, many angles, large grids and the kernels' frame batching."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_apertures, beamform_ensemble, ensemble_pd_from_channels, simulate_point
from rcabeam.fmas import signed_sqrt
from rcabeam.stsw import st_sw_pd

pytestmark = pytest.mark.cuda_extension


@pytest.mark.parametrize("frequency", [6e6, 15e6])
@pytest.mark.parametrize("angle_count", [16, 17])
def test_target_dmas(frequency: float, angle_count: int, random_iq, delay_reference, dmas_reference) -> None:
    """DMAS and OPW agree with NumPy at probe frequencies; DMAS takes two passes above 16 angles."""
    el = np.arange(4) * 0.1e-3
    geom = RCAGeometry(x_el=el, y_el=el, fs=frequency * 4, f_demod=frequency, fnumber=1)
    angles = np.linspace(-0.1, 0.1, angle_count)
    starts = 2e-6
    grid = (np.array([0.0, 1e-3]), np.array([7.9e-3, 8e-3]), np.array([-1e-3, 0.0]))
    rng = np.random.default_rng(3)
    rc = simulate_point(geom, angles, (0.0, 8e-3, 0.0), 1100, starts, "RC")
    cr = simulate_point(geom, angles, (0.0, 8e-3, 0.0), 1100, starts, "CR")
    r = (rc[..., None] * random_iq(rng, 35, complex)).astype(np.complex64)
    q = (cr[..., None] * random_iq(rng, 35, complex)).astype(np.complex64)
    rc_delayed, cr_delayed = delay_reference(r, q, angles, starts, grid, geom)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, starts, grid, geom, method="dmas"),
        dmas_reference(rc_delayed, cr_delayed),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        beamform_ensemble(r, q, angles, starts, grid, geom),
        rc_delayed[1].sum(axis=-2) + cr_delayed[1].sum(axis=-2),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("k", [2, 3, 4])
def test_stsw_tile_boundary(k, random_iq, delay_reference) -> None:
    """Scratch tiling must not change St-SW full-volume normalization."""
    geom = RCAGeometry(x_el=np.array([-0.001, 0.001]), y_el=np.array([-0.001, 0.001]), fs=1e6, f_demod=0.1e6)
    grid = (np.zeros(1), np.array([0.007]), np.linspace(-0.001, 0.001, 4097))
    angles = np.array([-0.08, -0.02, 0.05, 0.09])
    rng = np.random.default_rng(42)
    r = random_iq(rng, (16, 2, 4, 3))
    q = random_iq(rng, r.shape)
    r[:, :, 0] = 0  # Exercise zero-norm correlation series for k=4.
    (_, ar, _), (_, aq, _) = delay_reference(r, q, angles, 1e-6, grid, geom)
    expected = st_sw_pd(np.concatenate([ar, aq], axis=-2), np.arange(4), np.arange(4, 8), k=k)
    actual = ensemble_pd_from_channels(r, q, angles, 1e-6, grid, geom, method="st_sw", k=k)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("frames", [3, 4])
def test_opw_tile_boundary(frames: int, random_iq, delay_reference) -> None:
    """OPW, XDoppler and RC-FMAS agree with NumPy across the larger geometry tile boundary."""
    el = np.array([-0.05e-3, 0.05e-3])
    geom = RCAGeometry(x_el=el, y_el=el, fs=20e6, f_demod=15e6, fnumber=1)
    grid = (np.zeros(1), np.array([8e-3]), np.linspace(-1e-3, 1e-3, 16385))
    angles = np.array([-0.08, -0.02, 0.05, 0.09])
    rng = np.random.default_rng(7)
    r = random_iq(rng, (368, 2, 4, frames))
    q = random_iq(rng, r.shape)
    (_, ar, _), (_, aq, _) = delay_reference(r, q, angles, 2e-6, grid, geom)
    expected = ar.sum(axis=-2) + aq.sum(axis=-2)
    actual = beamform_ensemble(r, q, angles, 2e-6, grid, geom)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, 2e-6, grid, geom),
        np.mean(np.abs(expected) ** 2, axis=-1),
        rtol=1e-3,
        atol=1e-3,
    )
    xdoppler = ar.sum(axis=-2) * np.conj(aq.sum(axis=-2))
    fmas = signed_sqrt(ar).sum(axis=-2) * signed_sqrt(aq).sum(axis=-2)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, 2e-6, grid, geom, method="xdoppler"),
        np.abs(xdoppler.mean(axis=-1)),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, 2e-6, grid, geom, method="rc_fmas"),
        np.mean(np.abs(fmas) ** 2, axis=-1),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("frames", [2, 3, 4, 6, 8, 24, 64, 66, 68, 70, 72, 200])
@pytest.mark.parametrize("channels", [1, 17])
def test_frame_batching(frames: int, channels: int, random_iq, delay_reference) -> None:
    """Every method and output matches NumPy for any frame and channel count.

    Even frame counts take the cooperative kernel, which reads 64-frame batches and then an 8-,
    32- or 64-frame tail; odd counts take the scalar fallback. Odd channel counts leave partial
    vector loads, and the 3 x 5 lateral grid is not a whole number of 2 x 4 voxel patches.
    """
    el = np.array([0.001]) if channels == 1 else np.linspace(-0.006, 0.001, channels)
    geom = RCAGeometry(x_el=el, y_el=el, fs=1e6, f_demod=0.1e6, fnumber=1)
    grid = (np.array([-0.001, 0.0, 0.0005]), np.array([0.007]), np.linspace(-0.001, 0.001, 5))
    angles = np.array([-0.08, 0.02, 0.09])
    starts = np.array([1e-6, 2e-6, 3e-6])
    rng = np.random.default_rng(23)
    r = random_iq(rng, (16, channels, 3, frames))
    q = random_iq(rng, r.shape)
    args = (r, q, angles, starts, grid, geom)
    (_, ar, _), (_, aq, _) = delay_reference(*args)
    rc_sum, cr_sum = ar.sum(axis=-2), aq.sum(axis=-2)
    xdoppler = rc_sum * np.conj(cr_sum)
    fmas = signed_sqrt(ar).sum(axis=-2) * signed_sqrt(aq).sum(axis=-2)
    actual_r, actual_q = beamform_apertures(*args)
    np.testing.assert_allclose(actual_r, rc_sum, rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(actual_q, cr_sum, rtol=5e-4, atol=5e-4)
    for method, signal in (("opw", rc_sum + cr_sum), ("xdoppler", xdoppler), ("rc_fmas", fmas)):
        power = np.abs(signal.mean(axis=-1)) if method == "xdoppler" else np.mean(np.abs(signal) ** 2, axis=-1)
        np.testing.assert_allclose(beamform_ensemble(*args, method=method), signal, rtol=5e-4, atol=5e-4)
        np.testing.assert_allclose(ensemble_pd_from_channels(*args, method=method), power, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_dmas_response_scales_linearly(scale, unit_geometry):
    zero = unit_geometry.x_el
    raw = np.full((3, 1, 1, 1), scale, np.complex64)
    result = ensemble_pd_from_channels(raw, raw, zero, 0, (zero, np.ones(1), zero), unit_geometry, method="dmas")
    # Two coherent channels produce DMAS=2*scale, CCF=1/2 and ACF=1.
    np.testing.assert_allclose(result, scale, atol=0, rtol=2e-6)
