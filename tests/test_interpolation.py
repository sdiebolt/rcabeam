"""Nearest, linear and cubic fast-time interpolation: NumPy reference and every CUDA kernel."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_apertures, beamform_ensemble, ensemble_pd_from_channels
from rcabeam.dmas import dmas_ccf_acf_core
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


def test_invalid_mode_is_rejected():
    geom = RCAGeometry(x_el=np.zeros(1), y_el=np.zeros(1), fs=20e6, f_demod=15e6)
    iq = np.ones((8, 1, 1), np.complex64)
    grid = (np.zeros(1), np.array([4e-3]), np.zeros(1))
    with pytest.raises(ValueError, match="interpolation"):
        delay_rca_channel_data(iq, np.zeros(1), 0.0, grid, geom, "RC", use_cuda=False, interpolation="sinc")  # ty: ignore[invalid-argument-type]


def _scene(frames, seed=11):
    """Random IQ whose delays cross both ends of a short record, so edge taps matter."""
    rng = np.random.default_rng(seed)
    el = np.linspace(-1.2e-3, 1.2e-3, 7)
    geom = RCAGeometry(x_el=el, y_el=el, fs=20e6, f_demod=15e6, fnumber=1)
    angles = np.array([-0.1, 0.0, 0.08])
    starts = np.array([4.9e-6, 5.0e-6, 5.1e-6])
    grid = (np.linspace(-0.6e-3, 0.6e-3, 3), np.linspace(3.7e-3, 8.0e-3, 31), np.linspace(-0.6e-3, 0.6e-3, 3))
    shape = (48, el.size, angles.size, frames)
    r, q = (
        (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64),
        (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64),
    )
    return r, q, angles, starts, grid, geom


def _per_angle(r, q, angles, starts, grid, geom, mode):
    ar, aq, sr, sq, nr, nq = [], [], [], [], [], []
    for t in range(r.shape[-1]):
        s1, a1, n1 = delay_rca_channel_data(
            r[..., t], angles, starts, grid, geom, "RC", use_cuda=False, interpolation=mode
        )
        s2, a2, n2 = delay_rca_channel_data(
            q[..., t], angles, starts, grid, geom, "CR", use_cuda=False, interpolation=mode
        )
        ar.append(a1), aq.append(a2), sr.append(s1), sq.append(s2), nr.append(n1), nq.append(n2)
    return ar, aq, sr, sq, nr, nq


@pytest.mark.cuda_extension
@pytest.mark.parametrize("frames", [2, 3, 8, 66])  # Cooperative prefix and tails, plus the scalar fallback.
@pytest.mark.parametrize("mode", MODES)
def test_opw_xdoppler_rc_fmas_and_apertures_match_reference(mode, frames):
    r, q, angles, starts, grid, geom = _scene(frames)
    ar, aq, *_ = _per_angle(r, q, angles, starts, grid, geom, mode)
    ar, aq = np.stack(ar, axis=-1), np.stack(aq, axis=-1)  # (nx, nz, ny, angles, frames)
    scale = float(np.abs(ar).max())
    tolerance = {"rtol": 2e-4, "atol": 2e-4 * scale}
    rc_sum, cr_sum = ar.sum(axis=-2), aq.sum(axis=-2)
    np.testing.assert_allclose(  # ty: ignore[no-matching-overload]
        beamform_ensemble(r, q, angles, starts, grid, geom, interpolation=mode), rc_sum + cr_sum, **tolerance
    )
    np.testing.assert_allclose(
        beamform_ensemble(r, q, angles, starts, grid, geom, method="xdoppler", interpolation=mode),
        rc_sum * np.conj(cr_sum),
        rtol=2e-4,
        atol=2e-4 * scale**2,
    )
    fmas = signed_sqrt(ar).sum(axis=-2) * signed_sqrt(aq).sum(axis=-2)
    np.testing.assert_allclose(
        beamform_ensemble(r, q, angles, starts, grid, geom, method="rc_fmas", interpolation=mode),
        fmas,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(fmas).max()),
    )
    actual_r, actual_q = beamform_apertures(r, q, angles, starts, grid, geom, interpolation=mode)
    np.testing.assert_allclose(actual_r, rc_sum, **tolerance)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(actual_q, cr_sum, **tolerance)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, starts, grid, geom, interpolation=mode),
        np.mean(np.abs(rc_sum + cr_sum) ** 2, axis=-1),
        rtol=1e-3,
        atol=1e-3 * scale**2,
    )


@pytest.mark.cuda_extension
@pytest.mark.parametrize("mode", MODES)
def test_dmas_and_stsw_match_reference(mode):
    r, q, angles, starts, grid, geom = _scene(5)
    ar, aq, sr, sq, nr, nq = _per_angle(r, q, angles, starts, grid, geom, mode)
    dmas = np.mean(
        [
            dm * wc * wa
            for dm, wc, wa in (dmas_ccf_acf_core(*c, ccf_norm=n) for c, n in _dmas_args(ar, aq, sr, sq, nr, nq))
        ],
        axis=0,
    )
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, starts, grid, geom, method="dmas", interpolation=mode),
        dmas,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(dmas).max()),
    )
    iq = np.concatenate([np.stack(ar, axis=-1), np.stack(aq, axis=-1)], axis=-2)
    expected = st_sw_pd(iq, np.arange(3), np.arange(3, 6), k=2)
    np.testing.assert_allclose(
        ensemble_pd_from_channels(r, q, angles, starts, grid, geom, method="st_sw", k=2, interpolation=mode),
        expected,
        rtol=2e-3,
        atol=2e-3 * float(np.abs(expected).max()),
    )


def _dmas_args(ar, aq, sr, sq, nr, nq):
    for frame in range(len(ar)):
        yield (sr[frame], sq[frame], ar[frame], aq[frame]), nr[frame] + nq[frame]


@pytest.mark.cuda_extension
def test_modes_differ_and_linear_is_the_default():
    r, q, angles, starts, grid, geom = _scene(4)
    results = {m: beamform_ensemble(r, q, angles, starts, grid, geom, interpolation=m) for m in MODES}
    default = beamform_ensemble(r, q, angles, starts, grid, geom)
    np.testing.assert_array_equal(default, results["linear"])
    for a, b in (("nearest", "linear"), ("linear", "cubic"), ("nearest", "cubic")):
        assert not np.allclose(results[a], results[b], rtol=1e-3, atol=1e-3)


@pytest.mark.cuda_extension
@pytest.mark.parametrize("mode", MODES)
def test_fp16_opw_matches_fp32_within_storage_error(mode):
    r, q, angles, starts, grid, geom = _scene(4)
    full = beamform_ensemble(r, q, angles, starts, grid, geom, interpolation=mode)
    half = beamform_ensemble(r, q, angles, starts, grid, geom, interpolation=mode, iq_storage="float16")
    np.testing.assert_allclose(half, full, rtol=5e-3, atol=5e-3 * float(np.abs(full).max()))


@pytest.mark.cuda_extension
def test_workspace_uses_the_requested_mode():
    cp = pytest.importorskip("cupy")
    from rcabeam.gpu import OpwWorkspace

    r, q, angles, starts, grid, geom = _scene(4)
    for mode in MODES:
        workspace = OpwWorkspace(r.shape, angles, starts, grid, geom, interpolation=mode)
        workspace.pack(cp.asarray(r), cp.asarray(q))
        np.testing.assert_allclose(
            cp.asnumpy(workspace.reconstruct()),
            beamform_ensemble(r, q, angles, starts, grid, geom, interpolation=mode),
            rtol=1e-4,
            atol=1e-4,
        )
    with pytest.raises(ValueError, match="interpolation"):
        OpwWorkspace(r.shape, angles, starts, grid, geom, interpolation="sinc")  # ty: ignore[invalid-argument-type]


@pytest.mark.cuda_extension
def test_hybrid_dmas_only_supports_linear():
    r, q, angles, starts, grid, geom = _scene(2)
    with pytest.raises(ValueError, match="only supports linear"):
        ensemble_pd_from_channels(r, q, angles, starts, grid, geom, method="dmas_hybrid", interpolation="cubic")


@pytest.mark.cuda_extension
@pytest.mark.parametrize("frames", [2, 3, 8, 66])  # Cooperative prefix and tails, plus the scalar fallback.
def test_fmas_apertures_are_the_compressed_sums_whose_product_is_rc_fmas(frames):
    from rcabeam import beamform_apertures

    r, q, angles, starts, grid, geom = _scene(frames)
    ar, aq, *_ = _per_angle(r, q, angles, starts, grid, geom, "linear")
    ar, aq = np.stack(ar, axis=-1), np.stack(aq, axis=-1)  # (nx, nz, ny, angles, frames)
    rc, cr = beamform_apertures(r, q, angles, starts, grid, geom, method="rc_fmas")
    expected_rc, expected_cr = signed_sqrt(ar).sum(axis=-2), signed_sqrt(aq).sum(axis=-2)
    scale = float(np.abs(expected_rc).max())
    np.testing.assert_allclose(rc, expected_rc, rtol=2e-3, atol=2e-3 * scale)
    np.testing.assert_allclose(cr, expected_cr, rtol=2e-3, atol=2e-3 * scale)
    fmas = beamform_ensemble(r, q, angles, starts, grid, geom, method="rc_fmas")
    np.testing.assert_allclose(rc * cr, fmas, rtol=5e-3, atol=5e-3 * float(np.abs(fmas).max()))


@pytest.mark.cuda_extension
def test_aperture_method_is_validated():
    from rcabeam import beamform_apertures

    r, q, angles, starts, grid, geom = _scene(2)
    with pytest.raises(ValueError, match="method"):
        beamform_apertures(r, q, angles, starts, grid, geom, method="dmas")  # ty: ignore[invalid-argument-type]
