import numpy as np
import pytest

from rcabeam import RCAGeometry, dmas_ccf_acf_core, ensemble_pd_from_channels, simulate_point
from rcabeam.sim import _delay_numpy

FRAMES = 21
T_START = 2e-6


def _scene():
    """Noisy point target with slow-time phase on a small RCA."""
    rng = np.random.default_rng(3)
    el = np.linspace(-1.5e-3, 1.5e-3, 12)
    geom = RCAGeometry(x_el=el, y_el=el, fs=20e6, f_demod=15e6, fnumber=1)
    angles = np.linspace(-0.12, 0.12, 4)
    grid = (np.linspace(-1e-3, 1e-3, 5), np.linspace(6e-3, 9e-3, 40), np.linspace(-1e-3, 1e-3, 4))
    raw = []
    for config in ("RC", "CR"):
        data = np.stack(
            [
                simulate_point(geom, angles, (0.0, 7.5e-3, 0.3e-3), 300, T_START, config) * np.exp(0.3j * t)
                for t in range(FRAMES)
            ],
            axis=-1,
        )
        data = data + 0.05 * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
        raw.append(data.astype(np.complex64))
    return raw, angles, grid, geom


def test_matches_conventional_dmas():
    pytest.importorskip("cupy")
    (rc, cr), angles, grid, geom = _scene()
    conventional = ensemble_pd_from_channels(rc, cr, angles, T_START, grid, geom, method="dmas")
    hybrid = ensemble_pd_from_channels(rc, cr, angles, T_START, grid, geom, method="dmas_hybrid")
    assert hybrid.shape == conventional.shape
    assert np.unravel_index(hybrid.argmax(), hybrid.shape) == np.unravel_index(
        conventional.argmax(), conventional.shape
    )
    assert np.linalg.norm(hybrid - conventional) / np.linalg.norm(conventional) < 0.02


@pytest.mark.parametrize("chunk", [1, 5, 128])
def test_frame_chunk_does_not_change_the_mean(chunk):
    cp = pytest.importorskip("cupy")
    from rcabeam.dmas.hybrid import HybridDmasWorkspace

    (rc, cr), angles, grid, geom = _scene()
    device = [cp.asarray(v) for v in (rc, cr)]
    reference = HybridDmasWorkspace(rc.shape, angles, T_START, grid, geom, frame_chunk=FRAMES).reconstruct(*device)
    actual = HybridDmasWorkspace(rc.shape, angles, T_START, grid, geom, frame_chunk=chunk).reconstruct(*device)
    np.testing.assert_allclose(
        cp.asnumpy(actual), cp.asnumpy(reference), rtol=1e-5, atol=1e-3 * float(abs(reference).max())
    )


def test_per_angle_start_times_match_scalar():
    cp = pytest.importorskip("cupy")
    from rcabeam.dmas.hybrid import HybridDmasWorkspace

    (rc, cr), angles, grid, geom = _scene()
    device = [cp.asarray(v) for v in (rc, cr)]
    scalar = HybridDmasWorkspace(rc.shape, angles, T_START, grid, geom).reconstruct(*device)
    per_angle = HybridDmasWorkspace(rc.shape, angles, np.full(len(angles), T_START), grid, geom).reconstruct(*device)
    np.testing.assert_allclose(
        cp.asnumpy(per_angle), cp.asnumpy(scalar), rtol=1e-5, atol=1e-3 * float(abs(scalar).max())
    )


def test_guards():
    cp = pytest.importorskip("cupy")
    from rcabeam.dmas.hybrid import HybridDmasWorkspace

    (rc, cr), angles, grid, geom = _scene()
    with pytest.raises(ValueError, match="frame chunk"):
        HybridDmasWorkspace(rc.shape, angles, T_START, grid, geom, frame_chunk=0)
    workspace = HybridDmasWorkspace(rc.shape, angles, T_START, grid, geom)
    with pytest.raises(ValueError, match="channel shape"):
        workspace.reconstruct(cp.asarray(rc[..., :5]), cp.asarray(cr[..., :5]))
    with pytest.raises(ValueError, match="float32"):
        ensemble_pd_from_channels(rc, cr, angles, T_START, grid, geom, method="dmas_hybrid", iq_storage="float16")
    with pytest.raises(ValueError, match="nondecreasing"):
        HybridDmasWorkspace(rc.shape, angles, T_START, (grid[0], grid[1][::-1], grid[2]), geom)


@pytest.mark.cuda_extension
def test_affine_iq_on_depth_knots():
    """Broadside control: affine IQ makes linear interpolation exact, so DMAS has a known result."""
    cp = pytest.importorskip("cupy")
    from rcabeam.dmas.hybrid import HybridDmasWorkspace, _cuda_module, _prepare

    # Distinct apertures and frame-dependent complex values expose transpositions,
    # stale tables and accidentally summing the channels before the signed root.
    elements = np.array([-0.4e-3, 0.1e-3, 1.8e-3, 4.9e-3])
    geom = RCAGeometry(elements, elements[::-1], fs=20e6, f_demod=15e6, fnumber=1)
    angles = np.zeros(3)
    z = 8e-3 + np.arange(5) * geom.c / geom.f_demod
    grid = (np.array([-0.2e-3, 0.4e-3]), z, np.array([-0.8e-3, -0.1e-3, 0.5e-3]))
    rng = np.random.default_rng(42)
    raw = []
    for _ in range(2):
        coefficients = rng.standard_normal((2, 4, 3, 35)) + 1j * rng.standard_normal((2, 4, 3, 35))
        raw.append(np.complex64(coefficients[0] + np.arange(260)[:, None, None, None] * coefficients[1] / 200))
    frames = []
    for t in range(35):
        r, q = (
            _delay_numpy(data[..., t], angles, 2e-6, grid, geom, cfg, channels_out=True)  # ty: ignore[not-subscriptable]
            for cfg, data in zip(("RC", "CR"), raw, strict=True)
        )
        dm, ccf, acf = dmas_ccf_acf_core(r[0], q[0], r[1], q[1], ccf_norm=r[2] + q[2])
        frames.append(dm * ccf * acf)
    expected = np.mean(frames, axis=0)
    # A non-default step and slab size exercise the table construction directly.
    reconstruct = _prepare(raw[0].shape, grid, geom, angles, 2e-6, 0.75, 3, _cuda_module(), True)
    device = [cp.asarray(v) for v in raw]
    results = [cp.asnumpy(reconstruct(device))]
    # Frame chunks of 32 (plus a three-frame tail), 16 and 128 must all agree.
    for chunk in (32, 16, 128):
        workspace = HybridDmasWorkspace(raw[0].shape, angles, 2e-6, grid, geom, frame_chunk=chunk)
        results.append(cp.asnumpy(workspace.reconstruct(*device)))
    for result in results:
        np.testing.assert_allclose(result, expected, rtol=3e-4, atol=2e-6 * expected.max())
    # DMAS scales linearly with a common positive channel gain.
    np.testing.assert_allclose(
        cp.asnumpy(reconstruct([2 * v for v in device])), 2 * expected, rtol=3e-4, atol=4e-6 * expected.max()
    )
