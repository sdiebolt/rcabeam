"""NumPy reference delay: receive windows, block tiling and frame batching."""

import numpy as np
import pytest

from rcabeam import RCAGeometry, delay_rca_channel_data, delay_rca_channels, sim, simulate_point


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=pytest.mark.cuda_extension)])
def test_closed_receive_window(use_cuda, unit_geometry):
    zero = unit_geometry.x_el
    grid = (zero, np.array([0, 1.5, 2, 2.25]), zero)
    raw = np.arange(1, 4, dtype=np.complex64).reshape(3, 1, 1)
    _, angles, _ = delay_rca_channel_data(raw, zero, 0, grid, unit_geometry, "RC", use_cuda=use_cuda)
    np.testing.assert_array_equal(angles.ravel(), [1, 2.5, 3, 0])


def test_delay_tiles_preserve_grid_order(monkeypatch):
    el = np.array([-0.25, 0.5])
    geom = RCAGeometry(el, el, c=2, fs=1, f_demod=0.25)
    grid = (el, np.array([0.5, 1.5, 2.5]), -el)
    raw = np.arange(20, dtype=np.complex64).reshape(5, 2, 2)
    args = (raw, el, 0, grid, geom, "CR")
    expected = delay_rca_channel_data(*args, use_cuda=False)
    monkeypatch.setattr(sim, "_DELAY_BLOCK_PAIRS", 10)
    for got, ref in zip(delay_rca_channel_data(*args, use_cuda=False), expected, strict=True):
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("config", ["RC", "CR"])
def test_batched_delay_matches_independent_frames(config, monkeypatch, random_iq):
    raw = random_iq(np.random.default_rng(43), (16, 3, 2, 5))
    el = np.array([-0.25, 0.0, 0.5])
    geom = RCAGeometry(el, el[::-1], c=2, fs=3, f_demod=0.25)
    args = (np.array([-0.1, 0.13]), np.array([0.1, 0.2]), (el, el + 1.0, el[:2]), geom, config)
    monkeypatch.setattr(sim, "_DELAY_BLOCK_PAIRS", 16)
    batch = sim._delay_numpy(raw, *args, channels_out=True)
    expected = [sim._delay_numpy(frame, *args, channels_out=True) for frame in np.moveaxis(raw, -1, 0)]
    for axis in (0, 1):
        np.testing.assert_allclose(batch[axis], np.stack([v[axis] for v in expected], axis=-1), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(batch[2], expected[0][2])


def test_channel_data_angle_sums_match_the_das_delay():
    el = (np.arange(12) - 11 / 2) * 0.2e-3
    geom = RCAGeometry(x_el=el, y_el=el, fs=24e6, f_demod=6e6)
    angles = np.deg2rad(np.linspace(-4, 4, 3))
    grid = (np.linspace(-0.5e-3, 0.5e-3, 4), np.linspace(11.8e-3, 12.2e-3, 4), np.array([0.0]))
    ch = simulate_point(geom, angles, (0.0, 12e-3, 0.0), 320, 8e-6, "RC")
    _, angle_sum, _ = delay_rca_channel_data(ch, angles, 8e-6, grid, geom, "RC", use_cuda=False)
    np.testing.assert_allclose(angle_sum, delay_rca_channels(ch, angles, 8e-6, grid, geom, "RC", use_cuda=False))
