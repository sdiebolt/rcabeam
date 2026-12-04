"""Five-target RC15gV scene and reconstruction helpers shared by the benchmarks and examples."""

import numpy as np

from rcabeam.sim import RCAGeometry, depth_axis, simulate_point
from support import probe

# (x, z, y) position in meters and amplitude.
TARGETS = [
    ((0.0, 8.0e-3, 0.0), 1.0),
    ((-2.2e-3, 6.0e-3, 1.8e-3), 0.8),
    ((2.0e-3, 9.5e-3, -1.5e-3), 0.7),
    ((-1.2e-3, 11.2e-3, -2.4e-3), 0.6),
    ((2.6e-3, 7.2e-3, 2.5e-3), 0.5),
]


def target_voxels(grid):
    """Nearest (x, z, y) grid indices of each target.

    Parameters
    ----------
    grid : tuple of numpy.ndarray
        The x, z and y axes.

    Returns
    -------
    list of tuple of int
        One index triple per target.
    """
    return [
        tuple(int(np.argmin(abs(axis - position))) for axis, position in zip(grid, point, strict=True))
        for point, _ in TARGETS
    ]


def simulate_channels(geom, angles, nsamp, t_start, bandwidth_hz):
    """Simulate the targets as RC and CR channel data.

    Parameters
    ----------
    geom : RCAGeometry
        Array geometry.
    angles : numpy.ndarray
        Steering angles in radians.
    nsamp : int
        Samples per channel.
    t_start : float
        Time of the first sample in seconds.
    bandwidth_hz : float
        Pulse bandwidth.

    Returns
    -------
    tuple of numpy.ndarray
        RC and CR complex64 (samples, channels, angles) data.
    """
    return tuple(
        np.asarray(
            sum(
                amp * simulate_point(geom, angles, point, nsamp, t_start, config, bandwidth_hz=bandwidth_hz)
                for point, amp in TARGETS
            ),
            dtype=np.complex64,
        )
        for config in ("RC", "CR")
    )


def acquisition_geometry(grid_size, elements, angle_count, sampling_mode=probe.DEFAULT_MODE):
    """Steering angles, imaging grid and RC15gV geometry.

    Parameters
    ----------
    grid_size : int
        Lateral points per x and y axis.
    elements : int
        Elements per aperture.
    angle_count : int
        Steering angles per aperture, from -8 to 8 degrees.
    sampling_mode : str, default: "BS100BW"
        Verasonics IQ sampling mode.

    Returns
    -------
    angles : numpy.ndarray
        Steering angles in radians.
    grid : tuple of numpy.ndarray
        The x, z and y axes, 4-12 mm deep.
    geom : RCAGeometry
        Array geometry.
    """
    el = (np.arange(elements) - (elements - 1) / 2) * probe.PITCH_M
    geom = RCAGeometry(el, el, fs=probe.iq_rate_hz(sampling_mode), f_demod=probe.CENTER_HZ, fnumber=1)
    angles = np.deg2rad(np.linspace(-8, 8, angle_count))
    lateral = np.linspace(-4e-3, 4e-3, grid_size)
    grid = (lateral, depth_axis(4e-3, 12e-3, probe.CENTER_HZ), lateral.copy())
    return angles, grid, geom


def ensemble_scene(grid_size, elements, angle_count, frames, sampling_mode=probe.DEFAULT_MODE):
    """Static targets whose phase turns once over the ensemble.

    Parameters
    ----------
    grid_size, elements, angle_count : int
        As in `acquisition_geometry`.
    frames : int
        Ensemble length.
    sampling_mode : str, default: "BS100BW"
        Verasonics IQ sampling mode.

    Returns
    -------
    raw : list of numpy.ndarray
        RC and CR (samples, channels, angles, frames) data.
    angles, grid, geom
        As in `acquisition_geometry`.
    """
    angles, grid, geom = acquisition_geometry(grid_size, elements, angle_count, sampling_mode)
    phase = np.exp(2j * np.pi * np.arange(frames) / frames).astype(np.complex64)
    channels = simulate_channels(geom, angles, probe.sample_count(sampling_mode), probe.T_START_S, probe.BANDWIDTH_HZ)
    raw = [np.ascontiguousarray(v[..., None] * phase) for v in channels]
    return raw, angles, grid, geom


def hybrid_dmas(raw, grid, geom, angles, *, frame_chunk=32):
    """Hybrid DMAS-CCF-ACF response map.

    Parameters
    ----------
    raw : tuple of array_like
        RC and CR channel data, on the host or the device.
    grid : tuple of numpy.ndarray
        The x, z and y axes.
    geom : RCAGeometry
        Array geometry.
    angles : numpy.ndarray
        Steering angles in radians.
    frame_chunk : int, default: 32
        Frames per batch.

    Returns
    -------
    numpy.ndarray
        Host (x, z, y) map.
    """
    # Imported here so that the module works without a GPU.
    import cupy as cp

    from rcabeam.dmas.hybrid import HybridDmasWorkspace

    workspace = HybridDmasWorkspace(raw[0].shape, angles, probe.T_START_S, grid, geom, frame_chunk=frame_chunk)
    return cp.asnumpy(workspace.reconstruct(*raw))


def native_maps(raw, grid, geom, angles, method, interpolation="linear"):
    """Reconstruct with one CUDA ensemble method, accepting host or device channels.

    Unlike `rcabeam.ensemble_pd_from_channels`, this also accepts CuPy arrays and returns the
    St-SW weights.

    Parameters
    ----------
    raw : tuple of array_like
        RC and CR (samples, channels, angles, frames) data.
    grid : tuple of numpy.ndarray
        The x, z and y axes.
    geom : RCAGeometry
        Array geometry.
    angles : numpy.ndarray
        Steering angles in radians.
    method : str
        A method name of `rcabeam.ensemble`.
    interpolation : str, default: "linear"
        Fast-time interpolation.

    Returns
    -------
    volume : numpy.ndarray
        The (x, z, y) map, weighted for St-SW.
    weights : numpy.ndarray or None
        St-SW weights normalized to a peak of one, otherwise None.
    """
    # The compiled extension may be missing, so it is imported only when needed.
    from rcabeam._cuda_impl import ensemble_from_channels
    from rcabeam.ensemble import _METHODS, opw_voxel_order
    from rcabeam.sim import _scan_coords, check_interpolation

    scan = _scan_coords(grid)
    shape = tuple(map(len, grid))
    order = opw_voxel_order(shape) if method in ("xdoppler", "rc_fmas") else None
    if order is not None:
        scan = np.ascontiguousarray(scan[order])
    pd = np.empty((len(scan), 2), np.float32)
    weights = np.empty(len(scan) if method == "st_sw" else 0, np.float32)
    ensemble_from_channels(
        *raw,
        scan,
        np.float32(geom.x_el),
        np.float32(geom.y_el),
        np.float32(angles),
        np.full(len(angles), probe.T_START_S, np.float32),
        pd,
        np.empty((0, raw[0].shape[-1]), np.complex64),
        weights,
        geom.c,
        geom.fs,
        geom.f_demod,
        -1.0 if geom.fnumber is None else geom.fnumber,
        _METHODS[method],
        2,
        False,
        check_interpolation(interpolation),
    )
    if order is not None:
        volume = np.empty(shape, dtype=np.float32)
        volume.flat[order] = pd[:, 0]
        return volume, None
    volume = pd[:, 0].reshape(shape)
    if not weights.size:
        return volume, None
    weights = weights.reshape(shape)
    peak = weights.max()
    if peak > 0:
        weights /= peak
    return volume * weights, weights


def check_volume(volume, shape):
    """Reject a volume of the wrong shape or with nonfinite values.

    Parameters
    ----------
    volume : numpy.ndarray
        Reconstruction to check.
    shape : tuple of int
        Expected (x, z, y) shape.

    Raises
    ------
    ValueError
        Wrong shape or nonfinite values.
    """
    if volume.shape != shape or not np.isfinite(volume).all():
        raise ValueError("Expected a finite canonical (x, z, y) volume")
