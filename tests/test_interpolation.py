"""Nearest, linear and cubic fast-time interpolation: NumPy reference and every CUDA kernel."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_apertures, beamform_ensemble, ensemble_pd_from_channels
from rcabeam.fmas import signed_sqrt
from rcabeam.sim import _interpolate, delay_rca_channel_data
from rcabeam.stsw import st_sw_pd

MODES = ("nearest", "linear", "cubic")


def _sampled(values):
    """Complex samples shaped (samples, channels=1, frames=1)."""
    return (values + 1j * (0.5 * values + 1.0)).astype(np.complex64)[:, None, None]


@pytest.mark.parametrize("index", [2.0, 2.3, 4.5, 5.9, 7.25])
def test_reference_interpolation_values(index):
    samples = np.arange(12, dtype=np.float64)
    quadratic = _sampled(samples**2)
    lower, w = int(np.floor(index)), np.float32(index - np.floor(index))
    args = (np.array([0]), np.array([[lower]]), np.array([[[w]]], np.float32))
    expected = index**2 + 1j * (0.5 * index**2 + 1.0)
    # Catmull-Rom reproduces quadratics exactly, linear interpolation does not.
    np.testing.assert_allclose(_interpolate(quadratic, *args, "cubic")[0, 0, 0], expected, rtol=1e-5)
    nearest = round(index) if index % 1 != 0.5 else int(index) + 1
    np.testing.assert_allclose(_interpolate(quadratic, *args, "nearest")[0, 0, 0], quadratic[nearest, 0, 0])
    affine = _sampled(3.0 * samples - 2.0)
    for mode in ("linear", "cubic"):
        np.testing.assert_allclose(
            _interpolate(affine, *args, mode)[0, 0, 0], 3 * index - 2 + 1j * (0.5 * (3 * index - 2) + 1), rtol=1e-5
        )


@pytest.mark.parametrize("mode", MODES)
def test_reference_edges_repeat_the_nearest_sample(mode):
    data = _sampled(np.array([5.0, 1.0, 4.0, 2.0, 7.0]))
    last = data.shape[0] - 1
    channels = np.array([0])

    def at(lower, w):
        return _interpolate(data, channels, np.array([[lower]]), np.array([[[w]]], np.float32), mode)[0, 0, 0]

    np.testing.assert_allclose(at(0, 0.0), data[0, 0, 0])
    np.testing.assert_allclose(at(last, 0.0), data[last, 0, 0])
    assert np.isfinite(at(0, 0.5)) and np.isfinite(at(last - 1, 0.99))


def test_invalid_mode_is_rejected(unit_geometry):
    zero = unit_geometry.x_el
    iq = np.ones((8, 1, 1), np.complex64)
    with pytest.raises(ValueError, match="interpolation"):
        delay_rca_channel_data(
            iq,
            zero,
            0.0,
            (zero, np.ones(1), zero),
            unit_geometry,
            "RC",
            use_cuda=False,
            interpolation="sinc",  # ty: ignore[invalid-argument-type]
        )


def _scene(random_iq, frames, seed=11):
    """Random IQ whose delays cross both ends of a short record, so edge taps matter."""
    rng = np.random.default_rng(seed)
    el = np.linspace(-1.2e-3, 1.2e-3, 7)
    geom = RCAGeometry(x_el=el, y_el=el, fs=20e6, f_demod=15e6, fnumber=1)
    angles = np.array([-0.1, 0.0, 0.08])
    starts = np.array([4.9e-6, 5.0e-6, 5.1e-6])
    grid = (np.linspace(-0.6e-3, 0.6e-3, 3), np.linspace(3.7e-3, 8.0e-3, 31), np.linspace(-0.6e-3, 0.6e-3, 3))
    shape = (48, el.size, angles.size, frames)
    return random_iq(rng, shape), random_iq(rng, shape), angles, starts, grid, geom


@pytest.mark.cuda_extension
@pytest.mark.parametrize("frames", [2, 3, 8, 66])  # Cooperative prefix and tails, plus the scalar fallback.
@pytest.mark.parametrize("mode", MODES)
def test_opw_xdoppler_rc_fmas_and_apertures_match_reference(mode, frames, random_iq, delay_reference):
    scene = _scene(random_iq, frames)
    (_, ar, _), (_, aq, _) = delay_reference(*scene, interpolation=mode)  # (nx, nz, ny, angles, frames)
    scale = float(np.abs(ar).max())
    tolerance = {"rtol": 2e-4, "atol": 2e-4 * scale}
    rc_sum, cr_sum = ar.sum(axis=-2), aq.sum(axis=-2)
    np.testing.assert_allclose(  # ty: ignore[no-matching-overload]
        beamform_ensemble(*scene, interpolation=mode), rc_sum + cr_sum, **tolerance
    )
    np.testing.assert_allclose(
        beamform_ensemble(*scene, method="xdoppler", interpolation=mode),
        rc_sum * np.conj(cr_sum),
        rtol=2e-4,
        atol=2e-4 * scale**2,
    )
    fmas = signed_sqrt(ar).sum(axis=-2) * signed_sqrt(aq).sum(axis=-2)
    np.testing.assert_allclose(
        beamform_ensemble(*scene, method="rc_fmas", interpolation=mode),
        fmas,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(fmas).max()),
    )
    actual_r, actual_q = beamform_apertures(*scene, interpolation=mode)
    np.testing.assert_allclose(actual_r, rc_sum, **tolerance)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(actual_q, cr_sum, **tolerance)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(
        ensemble_pd_from_channels(*scene, interpolation=mode),
        np.mean(np.abs(rc_sum + cr_sum) ** 2, axis=-1),
        rtol=1e-3,
        atol=1e-3 * scale**2,
    )


@pytest.mark.cuda_extension
@pytest.mark.parametrize("mode", MODES)
def test_dmas_and_stsw_match_reference(mode, random_iq, delay_reference, dmas_reference):
    scene = _scene(random_iq, 5)
    rc_delayed, cr_delayed = delay_reference(*scene, interpolation=mode)
    dmas = dmas_reference(rc_delayed, cr_delayed)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(*scene, method="dmas", interpolation=mode),
        dmas,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(dmas).max()),
    )
    iq = np.concatenate([rc_delayed[1], cr_delayed[1]], axis=-2)
    expected = st_sw_pd(iq, np.arange(3), np.arange(3, 6), k=2)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(*scene, method="st_sw", k=2, interpolation=mode),
        expected,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(expected).max()),
    )


@pytest.mark.cuda_extension
def test_modes_differ_and_linear_is_the_default(random_iq):
    scene = _scene(random_iq, 4)
    results = {m: beamform_ensemble(*scene, interpolation=m) for m in MODES}
    np.testing.assert_array_equal(beamform_ensemble(*scene), results["linear"])
    for a, b in (("nearest", "linear"), ("linear", "cubic"), ("nearest", "cubic")):
        assert not np.allclose(results[a], results[b], rtol=1e-3, atol=1e-3)


@pytest.mark.cuda_extension
@pytest.mark.parametrize("mode", MODES)
def test_fp16_opw_matches_fp32_within_storage_error(mode, random_iq):
    scene = _scene(random_iq, 4)
    full = beamform_ensemble(*scene, interpolation=mode)
    half = beamform_ensemble(*scene, interpolation=mode, iq_storage="float16")
    np.testing.assert_allclose(half, full, rtol=5e-3, atol=5e-3 * float(np.abs(full).max()))


@pytest.mark.cuda_extension
def test_workspace_uses_the_requested_mode(random_iq):
    cp = pytest.importorskip("cupy")
    from rcabeam.gpu import OpwWorkspace

    r, q, angles, starts, grid, geom = scene = _scene(random_iq, 4)
    for mode in MODES:
        workspace = OpwWorkspace(r.shape, angles, starts, grid, geom, interpolation=mode)
        workspace.pack(cp.asarray(r), cp.asarray(q))
        np.testing.assert_allclose(
            cp.asnumpy(workspace.reconstruct()), beamform_ensemble(*scene, interpolation=mode), rtol=1e-4, atol=1e-4
        )
    with pytest.raises(ValueError, match="interpolation"):
        OpwWorkspace(r.shape, angles, starts, grid, geom, interpolation="sinc")  # ty: ignore[invalid-argument-type]


def test_hybrid_dmas_only_supports_linear(random_iq):
    with pytest.raises(ValueError, match="only supports linear"):
        ensemble_pd_from_channels(*_scene(random_iq, 2), method="dmas_hybrid", interpolation="cubic")


@pytest.mark.cuda_extension
@pytest.mark.parametrize("frames", [2, 3, 8, 66])  # Cooperative prefix and tails, plus the scalar fallback.
def test_fmas_apertures_are_the_compressed_sums_whose_product_is_rc_fmas(frames, random_iq, delay_reference):
    scene = _scene(random_iq, frames)
    (_, ar, _), (_, aq, _) = delay_reference(*scene)
    rc, cr = beamform_apertures(*scene, method="rc_fmas")
    expected_rc, expected_cr = signed_sqrt(ar).sum(axis=-2), signed_sqrt(aq).sum(axis=-2)
    scale = float(np.abs(expected_rc).max())
    np.testing.assert_allclose(rc, expected_rc, rtol=2e-3, atol=2e-3 * scale)
    np.testing.assert_allclose(cr, expected_cr, rtol=2e-3, atol=2e-3 * scale)
    fmas = beamform_ensemble(*scene, method="rc_fmas")
    np.testing.assert_allclose(rc * cr, fmas, rtol=5e-3, atol=5e-3 * float(np.abs(fmas).max()))


def test_aperture_method_is_validated(random_iq):
    with pytest.raises(ValueError, match="method"):
        beamform_apertures(*_scene(random_iq, 2), method="dmas")  # ty: ignore[invalid-argument-type]
