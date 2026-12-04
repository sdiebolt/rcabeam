"""Check batched methods against independent NumPy reconstruction."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_apertures, beamform_ensemble, ensemble_pd_from_channels
from rcabeam.ensemble import EnsembleTiming
from rcabeam.fmas import rc_fmas
from rcabeam.opw import opw_numpy
from rcabeam.stsw import st_sw_pd
from rcabeam.xdoppler import xdoppler_signal

RC_IDX, CR_IDX = np.arange(4), np.arange(4, 8)


@pytest.fixture(scope="module", params=[(f, n) for f in (1, 33, 200, 300) for n in (None, 1.0)], ids=str)
def scene(request, random_iq, delay_reference):
    """Random ensemble and its NumPy delays; frame counts cover partial warp tails."""
    frames, fnumber = request.param
    rng = np.random.default_rng(44)
    geom = RCAGeometry(
        x_el=np.array([-0.001, 0.001]), y_el=np.array([-0.0008, 0.0007]), fs=1e6, f_demod=0.1e6, fnumber=fnumber
    )
    angles = np.array([-0.08, -0.02, 0.05, 0.09])
    starts = np.array([1e-6, 2e-6, 1e-6, 3e-6])
    grid = (np.array([0.0, 0.008]), np.array([0.001, 0.007, 0.03]), np.array([0.0]))
    rc = random_iq(rng, (16, 2, 4, frames))
    cr = random_iq(rng, rc.shape)
    args = (rc, cr, angles, starts, grid, geom)
    return args, delay_reference(*args)


def _per_angle_iq(delayed):
    """RC then CR per-angle IQ, shaped (nx, nz, ny, angles, frames)."""
    return np.concatenate([delayed[0][1], delayed[1][1]], axis=-2)


@pytest.mark.cuda_extension
def test_apertures(scene):
    args, delayed = scene
    iq = _per_angle_iq(delayed)
    r, q = beamform_apertures(*args)
    np.testing.assert_allclose(r, iq[..., RC_IDX, :].sum(axis=-2), rtol=5e-4, atol=5e-4)
    np.testing.assert_allclose(q, iq[..., CR_IDX, :].sum(axis=-2), rtol=5e-4, atol=5e-4)


@pytest.mark.cuda_extension
@pytest.mark.parametrize("method", ["opw", "xdoppler", "rc_fmas"])
def test_signal_methods(scene, method):
    args, delayed = scene
    iq = _per_angle_iq(delayed)
    signals = {
        "opw": opw_numpy(iq),
        "xdoppler": xdoppler_signal(iq, RC_IDX, CR_IDX),
        "rc_fmas": rc_fmas(iq, RC_IDX, CR_IDX),
    }
    expected = signals[method]
    metrics: EnsembleTiming = {"raw_upload_seconds": -1.0}
    np.testing.assert_allclose(beamform_ensemble(*args, method=method, timings=metrics), expected, rtol=5e-4, atol=5e-4)
    assert np.isfinite(metrics["raw_upload_seconds"]) and metrics["raw_upload_seconds"] > 0
    power = np.abs(expected.mean(axis=-1)) if method == "xdoppler" else np.mean(np.abs(expected) ** 2, axis=-1)
    np.testing.assert_allclose(ensemble_pd_from_channels(*args, method=method), power, rtol=5e-4, atol=5e-4)


@pytest.mark.cuda_extension
def test_dmas(scene, dmas_reference):
    args, delayed = scene
    np.testing.assert_allclose(
        ensemble_pd_from_channels(*args, method="dmas"), dmas_reference(*delayed), rtol=5e-4, atol=5e-4
    )


@pytest.mark.cuda_extension
@pytest.mark.parametrize("k", [2, 3, 4])
def test_stsw(scene, k):
    args, delayed = scene
    expected = st_sw_pd(_per_angle_iq(delayed), RC_IDX, CR_IDX, k=k)
    np.testing.assert_allclose(ensemble_pd_from_channels(*args, method="st_sw", k=k), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.cuda_extension
@pytest.mark.parametrize("method", ["opw", "xdoppler", "rc_fmas", "dmas", "st_sw"])
def test_zero_input_gives_zero_power(scene, method):
    (rc, _, *rest), _ = scene
    zeros = np.zeros_like(rc)
    assert not ensemble_pd_from_channels(zeros, zeros, *rest, method=method).any()


def _small():
    """Valid inputs whose shapes the invalid cases break one at a time."""
    rc = np.zeros((3, 2, 2, 1), np.complex64)
    geom = RCAGeometry(x_el=np.zeros(2), y_el=np.zeros(2))
    return rc, rc, np.zeros(2), 0.0, (np.ones(1), np.ones(1), np.ones(1)), geom


@pytest.mark.parametrize(
    "change, kwargs, match",
    [
        ({"rc": np.zeros((3, 2, 2, 0), np.complex64)}, {}, "nonempty"),
        ({}, {"method": "unknown"}, "Unknown method"),
        ({"angles": np.zeros(3)}, {}, "Geometry must match"),
        ({"geom": RCAGeometry(x_el=np.zeros(3), y_el=np.zeros(3))}, {}, "Geometry must match"),
        ({"grid": (np.ones(1), np.array([np.nan]), np.ones(1))}, {}, "Grid axes"),
        ({"geom": RCAGeometry(x_el=np.zeros(2), y_el=np.zeros(2), c=0)}, {}, "Sound speed"),
        ({"geom": RCAGeometry(x_el=np.zeros(2), y_el=np.zeros(2), fnumber=0)}, {}, "F-number"),
        ({"angles": np.array([0.0, np.nan])}, {}, "finite"),
        ({}, {"method": "st_sw", "k": 1}, "St-SW"),
        ({}, {"method": "st_sw", "k": 5}, "St-SW"),
        ({}, {"method": "st_sw", "k": 3}, "St-SW"),  # More than the two angles.
        ({}, {"iq_storage": "float64"}, "IQ storage"),
        ({}, {"method": "xdoppler", "iq_storage": "float16"}, "OPW only"),
    ],
)
def test_invalid_ensemble(change, kwargs, match):
    """Malformed input is rejected before the CUDA extension is imported."""
    rc, cr, angles, t_start, grid, geom = _small()
    args = {"rc": rc, "cr": cr, "angles": angles, "t_start": t_start, "grid": grid, "geom": geom} | change
    if "rc" in change:
        args["cr"] = change["rc"]
    with pytest.raises(ValueError, match=match):
        ensemble_pd_from_channels(**args, **kwargs)


def test_only_compounding_methods_have_signals():
    with pytest.raises(ValueError, match="complex signal"):
        beamform_ensemble(*_small(), method="dmas")  # ty: ignore[invalid-argument-type]
