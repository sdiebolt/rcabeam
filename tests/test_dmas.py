"""Tests for DMAS-CCF-ACF RCA beamformers."""

import numpy as np

from rcabeam import (
    RCAGeometry,
    delay_rca_channel_data,
    dmas_bruteforce,
    dmas_ccf_acf_core,
    dmas_ccf_acf_frame,
    simulate_point,
)
from rcabeam.fmas import signed_sqrt


def test_dmas_factorized_matches_bruteforce(random_iq) -> None:
    """The factorized DMAS of the core matches the literal pairwise sum."""
    s = random_iq(np.random.default_rng(7), (5, 8))
    y_dmas, _, _ = dmas_ccf_acf_core(s[:, :3], s[:, 3:], s, s)
    np.testing.assert_allclose(y_dmas, dmas_bruteforce(s), rtol=1e-5)


def test_ccf_is_the_coherence_factor_without_the_dmas_diagonal(random_iq) -> None:
    """The CCF is the coherence factor of the signed roots minus 1/N, clipped at zero."""
    rng = np.random.default_rng(9)
    s_rc, s_cr = (random_iq(rng, (6, 2, 8), complex) for _ in range(2))
    s_rc = s_rc + 3  # Partially coherent channels, so that the clipping and the main lobe are both exercised.
    a = random_iq(rng, (6, 2, 4), complex)
    _, w_ccf, _ = dmas_ccf_acf_core(s_rc, s_cr, a, a)
    st = signed_sqrt(np.concatenate([s_rc, s_cr], axis=-1))
    n = st.shape[-1]
    coherence_factor = np.abs(st.sum(axis=-1)) ** 2 / (n * np.sum(np.abs(st) ** 2, axis=-1))
    np.testing.assert_allclose(w_ccf, np.maximum(coherence_factor - 1 / n, 0), rtol=1e-6, atol=1e-12)


def test_dmas_scalar_and_single_channel() -> None:
    """Single-channel and single-voxel reference outputs remain finite arrays."""
    np.testing.assert_array_equal(dmas_bruteforce(np.ones((3, 1), np.complex64)), np.zeros(3))
    for value in (0, 1):
        signal = np.full(2, value, dtype=np.complex64)
        for actual, expected in zip(
            dmas_ccf_acf_core(signal, signal, signal, signal),
            dmas_ccf_acf_core(signal[None], signal[None], signal[None], signal[None]),
            strict=True,
        ):
            assert isinstance(actual, np.ndarray) and actual.shape == ()
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected[0])


F0 = 6e6
ELEMENTS = (np.arange(16) - 15 / 2) * 0.2e-3
GEOM = RCAGeometry(x_el=ELEMENTS, y_el=ELEMENTS, fs=4 * F0, f_demod=F0)
POINT = (0.0, 12e-3, 0.0)
GRID = (np.linspace(-0.6e-3, 0.6e-3, 5), np.linspace(11.7e-3, 12.3e-3, 5), np.linspace(-0.6e-3, 0.6e-3, 5))


def test_dmas_frame_focuses_point() -> None:
    """DMAS frame output peaks near a synthetic point target."""
    angles = np.deg2rad(np.linspace(-4, 4, 4))
    rc = simulate_point(GEOM, angles, POINT, 340, 8e-6, "RC")
    cr = simulate_point(GEOM, angles, POINT, 340, 8e-6, "CR")
    out = dmas_ccf_acf_frame(rc, cr, angles, angles, 8e-6, 8e-6, GRID, GEOM)
    peak = np.unravel_index(np.argmax(out["dmas_ccf_acf"]), out["dmas_ccf_acf"].shape)
    expected = [np.argmin(abs(axis - p)) for axis, p in zip(GRID, POINT, strict=True)]
    assert all(abs(a - b) <= 1 for a, b in zip(peak, expected, strict=True))


def test_dmas_frame_keeps_each_aperture_its_angles_and_start() -> None:
    """RC and CR may use different angle sets and sample starts."""
    angles_rc, angles_cr = np.deg2rad([-4.0, 0.0, 4.0]), np.deg2rad([-2.0, 3.0])
    t0_rc, t0_cr = 8e-6, 8.2e-6
    rc = simulate_point(GEOM, angles_rc, POINT, 340, t0_rc, "RC")
    cr = simulate_point(GEOM, angles_cr, POINT, 340, t0_cr, "CR")
    out = dmas_ccf_acf_frame(rc, cr, angles_rc, angles_cr, t0_rc, t0_cr, GRID, GEOM)
    s_rc, a_rc, n_rc = delay_rca_channel_data(rc, angles_rc, t0_rc, GRID, GEOM, "RC", use_cuda=False)
    s_cr, a_cr, n_cr = delay_rca_channel_data(cr, angles_cr, t0_cr, GRID, GEOM, "CR", use_cuda=False)
    expected = np.prod(dmas_ccf_acf_core(s_rc, s_cr, a_rc, a_cr, ccf_norm=n_rc + n_cr), axis=0)
    for actual, desired in ((out["a_rc"], a_rc), (out["a_cr"], a_cr), (out["dmas_ccf_acf"], expected)):
        np.testing.assert_allclose(actual, desired, rtol=1e-3, atol=1e-3 * float(np.abs(desired).max()))
