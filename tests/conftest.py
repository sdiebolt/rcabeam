"""Shared test helpers, and the skipping of CUDA extension tests when the extension is not built."""

from importlib import import_module

import numpy as np
import pytest

from rcabeam import RCAGeometry
from rcabeam.dmas import dmas_ccf_acf_core
from rcabeam.sim import _delay_numpy


def pytest_runtest_setup(item):
    if item.get_closest_marker("cuda_extension"):
        try:
            import_module("rcabeam._cuda_impl")
        except ModuleNotFoundError as error:
            if error.name != "rcabeam._cuda_impl":
                raise
            pytest.skip("requires the built rcabeam CUDA extension")


def _random_iq(rng, shape, dtype=np.complex64):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def _delay_reference(rc, cr, angles, t_start, grid, geom, interpolation="linear"):
    return tuple(
        _delay_numpy(raw, angles, t_start, grid, geom, config, channels_out=True, interpolation=interpolation)
        for raw, config in ((rc, "RC"), (cr, "CR"))
    )


def _dmas_reference(rc_delayed, cr_delayed):
    (s_rc, a_rc, n_rc), (s_cr, a_cr, n_cr) = rc_delayed, cr_delayed
    # The core reduces the last axis, so frames move to the front.
    frames_first = (np.moveaxis(v, -1, 0) for v in (s_rc, s_cr, a_rc, a_cr))
    y_dmas, w_ccf, w_acf = dmas_ccf_acf_core(*frames_first, ccf_norm=n_rc + n_cr)
    return np.mean(y_dmas * w_ccf * w_acf, axis=0)


def _matrix_with_spectrum(values, rows=13, seed=47):
    rng = np.random.default_rng(seed)
    frames = len(values)
    left, _ = np.linalg.qr(_random_iq(rng, (rows, frames), complex))
    right, _ = np.linalg.qr(_random_iq(rng, (frames, frames), complex))
    return (left * values) @ right.conj().T, left, right


@pytest.fixture(scope="session")
def random_iq():
    """``random_iq(rng, shape, dtype=np.complex64)`` draws complex standard normal samples."""
    return _random_iq


@pytest.fixture(scope="session")
def delay_reference():
    """``delay_reference(rc, cr, angles, t_start, grid, geom, interpolation="linear")`` delays with NumPy.

    Returns ``(channel sums, per-angle sums, active channel counts)`` for RC, then CR. Frames stay on the
    trailing axis.
    """
    return _delay_reference


@pytest.fixture(scope="session")
def dmas_reference():
    """``dmas_reference(rc_delayed, cr_delayed)`` is the slow-time mean of DMAS-CCF-ACF of delayed frames."""
    return _dmas_reference


@pytest.fixture(scope="session")
def matrix_with_spectrum():
    """``matrix_with_spectrum(values, rows=13, seed=47)`` returns ``(matrix, left, right)`` with singular values."""
    return _matrix_with_spectrum


@pytest.fixture
def unit_geometry():
    """One element at the origin, c = 2 m/s, fs = 1 Hz, no demodulation and the full aperture."""
    zero = np.zeros(1)
    return RCAGeometry(zero, zero, c=2, fs=1, f_demod=0, fnumber=None)


@pytest.fixture
def opw_scene():
    """``(angles, grid, geom)`` of a three-element probe imaging 30 voxels with four angles."""
    elements = np.linspace(-0.001, 0.001, 3)
    geom = RCAGeometry(elements, elements, fs=2e6, f_demod=1e6)
    grid = (np.linspace(-0.001, 0.001, 3), np.array([0.005, 0.007]), np.linspace(-0.001, 0.003, 5))
    return np.linspace(-0.1, 0.1, 4), grid, geom
