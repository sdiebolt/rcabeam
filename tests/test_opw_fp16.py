"""Check opt-in half storage without changing FP32 reconstruction arithmetic."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, beamform_ensemble, ensemble_pd_from_channels

pytestmark = pytest.mark.cuda_extension


def _fp16(iq):
    """Round the real and imaginary parts to float16."""
    return (iq.real.astype(np.float16) + 1j * iq.imag.astype(np.float16)).astype(np.complex64)


@pytest.mark.parametrize("frames", [1, 3, 8, 66, 200])  # Scalar, cooperative and partial frame batches.
def test_half_storage_matches_quantized_fp32(frames: int, random_iq, opw_scene) -> None:
    """Half storage equals FP32 reconstruction of explicitly rounded inputs."""
    angles, grid, geom = opw_scene
    rng = np.random.default_rng(111)
    shape = (48, 3, 4, frames)
    rc, cr = random_iq(rng, shape), random_iq(rng, shape)
    for scale in (0.0, 1.0, 1e-4, 1e-6):
        a, b = rc * scale, cr * scale
        expected = beamform_ensemble(_fp16(a), _fp16(b), angles, 1e-6, grid, geom)
        actual = beamform_ensemble(a, b, angles, 1e-6, grid, geom, iq_storage="float16")
        pd = ensemble_pd_from_channels(a, b, angles, 1e-6, grid, geom, iq_storage="float16")
        assert actual.dtype == np.complex64 and pd.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=max(scale * 2e-5, 1e-12))
        np.testing.assert_allclose(pd, np.mean(abs(actual) ** 2, axis=-1), rtol=1e-4, atol=max(scale**2 * 1e-4, 1e-20))
        if scale:
            original = beamform_ensemble(a, b, angles, 1e-6, grid, geom)
            assert np.linalg.norm(actual - original) / np.linalg.norm(original) < 0.04


@pytest.mark.parametrize("value", [70000.0, 70000j, float("inf"), float("nan")])
def test_half_storage_rejects_unrepresentable_values(value) -> None:
    elements = np.array([0.0])
    geom = RCAGeometry(elements, elements, fs=2e6, f_demod=1e6)
    grid = (elements, np.array([0.005]), elements)
    angles = np.array([0.0, 0.05])
    data = np.zeros((48, 1, 2, 3), dtype=np.complex64)
    invalid = data.copy()
    invalid[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="FP16 IQ requires"):
        ensemble_pd_from_channels(invalid, data, angles, 1e-6, grid, geom, iq_storage="float16")
