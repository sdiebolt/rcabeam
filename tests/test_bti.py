"""Cross-BTI and FMAS-BTI coherence maps and the tensor orientation estimator."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, signed_sqrt
from rcabeam.bti import bti_coherence, compound_channels, cross_coherence, kernel_grid, tensor_orientation


def _complex(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _direct_coherence(rc, cr, x_index, y_index, subaperture):
    """Literal definition: every lateral position and RC x CR sub-aperture pair, one at a time."""
    nx, nz, ny, n_rc = rc.shape[:4]
    n_cr = cr.shape[3]
    frames = rc.shape[4] if rc.ndim == 5 else 1
    rc, cr = rc.reshape(nx, nz, ny, n_rc, frames), cr.reshape(nx, nz, ny, n_cr, frames)
    half, span = (subaperture - 1) // 2, max(n_rc, n_cr) - 1
    total = np.zeros((2 * span + 1, 2 * span + 1), complex)
    count = np.zeros(total.shape)
    for i, n_v in enumerate(x_index):
        for j, n_v_prime in enumerate(y_index):
            for n in range(half, n_rc - half):
                a = rc[i, :, j, n - half : n + half + 1].astype(complex).sum(axis=1).ravel()
                for m in range(half, n_cr - half):
                    b = cr[i, :, j, m - half : m + half + 1].astype(complex).sum(axis=1).ravel()
                    norm = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
                    cell = (span + n - n_v, span + n_v_prime - m)
                    total[cell] += np.vdot(b, a) / norm if norm > 0 else 0
                    count[cell] += 1
    with np.errstate(invalid="ignore"):
        result = total / count
    result /= result[span, span]
    result[count == 0] = np.nan
    return result


@pytest.mark.parametrize("subaperture", [1, 3])
@pytest.mark.parametrize("frames", [None, 2])
def test_cross_coherence_matches_the_literal_definition(subaperture, frames):
    rng = np.random.default_rng(5)
    tail = () if frames is None else (frames,)
    rc, cr = _complex(rng, (2, 4, 3, 7, *tail)), _complex(rng, (2, 4, 3, 5, *tail))
    x_index, y_index = np.array([2, 4]), np.array([1, 2, 3])
    coherence, lags = cross_coherence(rc, cr, x_index, y_index, subaperture=subaperture)
    expected = _direct_coherence(rc, cr, x_index, y_index, subaperture)
    np.testing.assert_array_equal(lags, np.arange(-6, 7))
    np.testing.assert_array_equal(np.isnan(coherence), np.isnan(expected))
    np.testing.assert_allclose(coherence, expected, atol=1e-12)
    assert coherence[6, 6] == pytest.approx(1)


def test_fmas_coherence_sums_every_angle_pair():
    """sgnsqrt is multiplicative, so FMAS-BTI's products equal the RC x CR angle-pair sum."""
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((3, 4, 5)) + 1j * rng.standard_normal((3, 4, 5)), rng.standard_normal((3, 6, 2))
    y = y + 1j * rng.standard_normal((3, 6, 2))
    compounded = signed_sqrt(x).sum(-1)[:, :, None] * np.conj(signed_sqrt(y).sum(-1))[:, None, :]
    pairs = sum(signed_sqrt(x[..., m][:, :, None] * np.conj(y[..., p])[:, None, :]) for m in range(5) for p in range(2))
    np.testing.assert_allclose(compounded, pairs)


def _small_acquisition(rng, frames=None):
    el = (np.arange(6) - 2.5) * 0.2e-3
    geom = RCAGeometry(el, el, fs=24e6, f_demod=6e6, fnumber=None)
    angles = np.deg2rad([-6.0, 0.0, 7.0])
    starts = np.array([6.0e-6, 6.1e-6, 6.2e-6])
    tail = () if frames is None else (frames,)
    return geom, angles, starts, _complex(rng, (120, 6, 3, *tail))


@pytest.mark.parametrize("config", ["RC", "CR"])
def test_fmas_compounds_the_signed_root_of_each_angle(config):
    rng = np.random.default_rng(1)
    geom, angles, starts, iq = _small_acquisition(rng)
    grid = kernel_grid(geom, [1, 2], [2, 3, 4], 7.5e-3 + np.arange(-2, 3) * 1540 / (2 * geom.fs))
    per_angle = [
        compound_channels(iq[:, :, [m]], angles[[m]], starts[m], grid, geom, config, method="cross", use_cuda=False)
        for m in range(len(angles))
    ]
    expected = sum(signed_sqrt(channels) for channels in per_angle)
    actual = compound_channels(iq, angles, starts, grid, geom, config, method="fmas", use_cuda=False)
    assert actual.shape == (2, 5, 3, 6)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        compound_channels(iq, angles, starts, grid, geom, config, method="cross", use_cuda=False),
        sum(per_angle),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("method", ["cross", "fmas"])
def test_frames_pool_into_one_map(method):
    rng = np.random.default_rng(2)
    geom, angles, starts, iq = _small_acquisition(rng, frames=2)
    depths = 7.5e-3 + np.arange(-2, 3) * 1540 / (2 * geom.fs)
    grid = kernel_grid(geom, [2, 3], [2, 3], depths)
    stacked = compound_channels(iq, angles, starts, grid, geom, "RC", method=method, use_cuda=False)
    single = [
        compound_channels(iq[..., f], angles, starts, grid, geom, "RC", method=method, use_cuda=False) for f in (0, 1)
    ]
    np.testing.assert_allclose(stacked, np.stack(single, axis=-1), rtol=1e-5, atol=1e-6)
    pooled, _ = bti_coherence(iq, iq, angles, starts, geom, [2, 3], [2, 3], depths, subaperture=3, method=method)
    direct = _direct_coherence(
        stacked,
        compound_channels(iq, angles, starts, grid, geom, "CR", method=method, use_cuda=False),
        [2, 3],
        [2, 3],
        3,
    )
    np.testing.assert_allclose(pooled, direct, atol=1e-5)


def _ridge(theta_deg, along=12.0, across=5.0, span=20):
    """Coherence map shaped as a Gaussian ridge along theta."""
    lags = np.arange(-span, span + 1)
    dx, dy = np.meshgrid(lags, lags, indexing="ij")
    angle = np.deg2rad(theta_deg)
    u, v = dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)
    return np.exp(-((u / along) ** 2) - (v / across) ** 2).astype(complex), lags


@pytest.mark.parametrize("theta", [0.0, 30.0, 75.0, 120.0, 160.0])
def test_tensor_recovers_the_ridge_direction(theta):
    coherence, lags = _ridge(theta)
    estimate, fa = tensor_orientation(coherence, lags, r_max=18)
    assert abs((estimate - theta + 90) % 180 - 90) < 1
    assert fa > 0.2


def test_tensor_of_an_isotropic_or_empty_map():
    coherence, lags = _ridge(0.0, along=8.0, across=8.0)
    assert tensor_orientation(coherence, lags, r_max=18)[1] < 0.02
    coherence[:] = np.nan
    assert all(np.isnan(tensor_orientation(coherence, lags)))
    with pytest.raises(ValueError, match="square"):
        tensor_orientation(coherence[:, :-1], lags)
    with pytest.raises(ValueError, match="radii"):
        tensor_orientation(_ridge(0.0)[0], lags, r_min=5, r_max=2)


def test_rejects_invalid_kernels_and_sub_apertures():
    rng = np.random.default_rng(3)
    rc, cr = _complex(rng, (1, 3, 1, 8)), _complex(rng, (1, 3, 1, 8))
    for subaperture in (0, 2, 9, True, 3.0):
        with pytest.raises(ValueError, match="subaperture"):
            cross_coherence(rc, cr, [4], [4], subaperture=subaperture)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="lag 0"):
        cross_coherence(rc, cr, [0], [4], subaperture=5)  # The kernel is too close to the edge.
    with pytest.raises(ValueError, match="x_index"):
        cross_coherence(rc, cr, [8], [4], subaperture=1)
    with pytest.raises(ValueError, match="kernel grid"):
        cross_coherence(rc, cr, [3, 4], [4], subaperture=1)
    with pytest.raises(ValueError, match="share"):
        cross_coherence(rc, cr[:, :2], [4], [4], subaperture=1)
    geom, angles, starts, iq = _small_acquisition(rng)
    with pytest.raises(ValueError, match="method"):
        bti_coherence(iq, iq, angles, starts, geom, [2], [2], [7e-3], subaperture=1, method="dmas")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="depths"):
        kernel_grid(geom, [2], [2], [-1e-3])
    with pytest.raises(ValueError, match="y_index"):
        kernel_grid(geom, [2], [2.0], [7e-3])


def test_silent_channels_give_an_unmeasured_map():
    zeros = np.zeros((1, 3, 1, 6), np.complex64)
    coherence, lags = cross_coherence(zeros, zeros, [3], [3], subaperture=3)
    assert np.isnan(coherence).all()
    assert all(np.isnan(tensor_orientation(coherence, lags)))
