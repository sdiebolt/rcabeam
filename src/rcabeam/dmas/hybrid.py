"""Faster approximate DMAS-CCF-ACF on the GPU.

Channels are delayed through tables at half-sample steps. The per-angle sums, used
by the ACF, are beamformed on one reference plane per aperture at the center of
the grid, interpolated in depth with cubic splines and mapped to the other planes
with the two-stage row-column method of Præsius, Jørgensen and Jensen,
"Real-Time Full-Volume Row-Column Imaging", IEEE TUFFC 72(1), 2025,
https://doi.org/10.1109/TUFFC.2024.3509683. That mapping was derived for
diverging waves; with plane waves it loses accuracy away from the reference plane
(about 0.3 wavelengths of path error at 15 MHz and ±4 mm), which adds to this
method's error. Experimental: not validated on acquired data.
"""

from operator import index
from pathlib import Path

import cupy as cp
import numpy as np
from numpy.typing import NDArray

from rcabeam.sim import RCAGeometry, _fnumber_arg, _starts

SAMPLES_PER_WAVELENGTH = 4  # Baseband reference planes are smooth, so far fewer samples than RF suffice.


def _plane_layout(axis):
    """Return the reference plane at the center of the axis, and each coordinate's offset from it."""
    center = np.float32((float(axis.min()) + float(axis.max())) / 2)
    return center, axis - center


def _plan(shape, angles, t_start, grid, geom):
    """Validate the acquisition and build the reference-plane layout and padded depth axis."""
    if len(shape) != 4 or any(index(n) < 1 for n in shape) or shape[0] < 2:
        raise ValueError("Expected nonempty (samples, channels, angles, frames), samples >=2")
    shape = tuple(index(n) for n in shape)
    if len(grid) != 3 or any(np.ndim(v) != 1 or not len(v) for v in (*grid, angles, geom.x_el, geom.y_el)):
        raise ValueError("Grid, angles and elements must be nonempty vectors")
    axes = tuple(np.array(v, dtype=np.float32, copy=True) for v in grid)
    angles = np.array(angles, dtype=np.float32, copy=True)
    elements = tuple(np.array(v, dtype=np.float32, copy=True) for v in (geom.x_el, geom.y_el))
    if len(angles) != shape[2] or any(len(v) != shape[1] for v in elements):
        raise ValueError("Geometry must match channel and angle dimensions")
    starts = _starts(t_start, len(angles))
    fn = _fnumber_arg(geom)
    constants = np.asarray([geom.c, geom.fs, geom.f_demod, fn], dtype=np.float32)
    if not all(np.isfinite(v).all() for v in (*axes, angles, *elements, starts, constants)):
        raise ValueError("Geometry and sampling must be finite")
    if min(constants[:3]) <= 0 or (geom.fnumber is not None and fn <= 0):
        raise ValueError("Require positive c/fs/carrier/F-number")
    if np.any(axes[1] <= 0) or np.any(np.abs(angles) >= np.pi / 2):
        raise ValueError("Require positive depths and steering angles strictly within +/-pi/2")
    x, z, y = axes
    layouts = [_plane_layout(axis) for axis in (x, y)]
    slopes = np.tan(angles / 2)
    shifts = np.concatenate([(offset[:, None] * slopes).ravel() for _, offset in layouts])
    dz = np.float32(geom.c / geom.f_demod / SAMPLES_PER_WAVELENGTH)
    if not np.isfinite(dz) or dz <= 0:
        raise ValueError("Reference-depth spacing is not representable in float32")
    z0 = np.float32(z.min() + shifts.min() - 2 * dz)
    end = float(z.max() + shifts.max() + 2 * dz)
    if not np.isfinite([z0, end]).all():
        raise ValueError("Mapped reference depths must be finite")
    if z0 <= 0:
        raise ValueError("Mapped reference planes reach nonpositive depths; reduce steering/FoV or increase depth")
    npz = int(np.ceil((end - z0) / dz)) + 1
    if max(*shape, *(len(v) for v in axes), npz) > np.iinfo(np.int32).max:
        raise ValueError("Plane dimensions must fit signed int32")
    plane_z = z0 + np.arange(npz, dtype=np.float32) * dz
    return angles, starts, axes, elements, layouts, slopes, plane_z


def _spline_factors(n):
    """Thomas factors for uniform not-a-knot spline, including endpoint rows."""
    upper, inverse = np.zeros(n, np.float32), np.zeros(n, np.float32)
    inverse[1] = inverse[-2] = 1 / 6
    for i in range(2, n - 2):
        inverse[i] = 1 / (4 - upper[i - 1])
        upper[i] = inverse[i]
    return upper, inverse


def _reference_wavenumbers(angles, geom):
    k = 2 * np.pi * geom.f_demod / geom.c
    theta = angles.astype(np.float64)
    return k * (1 + np.cos(theta)), k * np.sin(theta)


def _cuda_module():
    return cp.RawModule(code=Path(__file__).with_name("hybrid.cu").read_text())


def _pack(raw):
    return [cp.ascontiguousarray(cp.asarray(channel).transpose(1, 2, 0, 3)) for channel in raw]


def _delay_table(kernel, packed, tx, first, knots, step):
    """Delay every channel of one depth slab to ``knots`` half-sample steps, summed over angles."""
    nc, na, ns, nt = packed.shape
    lateral = tx.shape[1]
    entries = lateral * nc * knots
    buf = cp.empty((entries, nt), cp.complex64)
    kernel(
        (entries, (nt + 127) // 128),
        (128,),
        (packed, tx, buf, *map(np.int32, (ns, nc, na, nt, lateral, first, knots)), np.float32(step)),
    )
    return buf


def _plane_geometry(shape, grid, geom, angles, t_start):
    a, starts, axes, elements, layouts, slopes, knots = _plan(shape, angles, t_start, grid, geom)
    x, z, y = axes

    device_knots = cp.asarray(knots)
    kz, ku = _reference_wavenumbers(a, geom)
    plan = []
    for v, u, el, (center, offset) in zip((x, y), (y, x), elements, layouts[::-1], strict=True):
        d = cp.asarray(v)[:, None, None] - cp.asarray(el)[:, None]
        r = cp.sqrt(device_knots**2 + d**2)
        excess = d**2 / ((r + device_knots) * geom.c)
        phase = 2 * np.pi * geom.f_demod * excess
        aperture = cp.ones_like(r) if geom.fnumber is None else abs(d) <= device_knots / (2 * geom.fnumber)
        prx = cp.stack((r * (geom.fs / geom.c), cp.cos(phase), cp.sin(phase), aperture), axis=-1)
        ptx = ((knots[:, None] * np.cos(a) + center * np.sin(a)) / geom.c - starts) * geom.fs
        dz = np.float32(geom.c / geom.f_demod / SAMPLES_PER_WAVELENGTH)
        pos = (z[:, None, None] + offset[:, None] * slopes - knots[0]) / dz
        phase = z[:, None, None] * kz + u[:, None] * ku
        tx = np.stack((pos, np.cos(phase), np.sin(phase), np.zeros_like(pos)), axis=-1)
        plan.append(tuple(cp.asarray(val, dtype=cp.float32) for val in (prx, ptx, tx)))
    return plan, len(knots)


def _prepare(shape, grid, geom, angles, t_start, step, slab, mod):
    """Precompute geometry shared by successive ensembles on this acquisition grid."""
    x, z, y = grid
    if np.any(np.diff(z) < 0):
        raise ValueError("Hybrid depth slabs require a nondecreasing depth axis")
    ns, nc, na, _ = shape
    starts = np.broadcast_to(np.asarray(t_start, dtype=np.float64), (na,))
    plan, nk = _plane_geometry(shape, grid, geom, angles, t_start)
    channel, angle_plane, spline, finish = (
        mod.get_function(k) for k in ("channel_table", "angle_plane", "spline", "finish_hybrid")
    )
    upper, inv = map(cp.asarray, _spline_factors(nk))
    tables_rx = []
    anchors = []
    slab_sizes = []
    # Absolute sample coordinates shared across the slab, relative to its first depth.
    # The center is the anchor for the small angle-dependent residual delay/phase.
    anchor_id = np.minimum((np.arange(len(z)) // slab) * slab + slab // 2, len(z) - 1)
    dz = z - z[anchor_id]
    common_shift = (z - z[(np.arange(len(z)) // slab) * slab]) * (2 * geom.fs / geom.c)
    for v, u, el in ((x, y, geom.x_el), (y, x, geom.y_el)):
        # Incorporate the common steering rotation once per receive coefficient.
        dv = cp.asarray(v, dtype=cp.float32)[:, None] - cp.asarray(el, dtype=cp.float32)
        zz = cp.asarray(z, dtype=cp.float32)[:, None, None]
        receive = cp.sqrt(zz**2 + dv**2) / geom.c
        active = cp.ones_like(receive, dtype=bool) if geom.fnumber is None else abs(dv) <= zz / (2 * geom.fnumber)
        delta = (receive - zz / geom.c) * geom.fs + cp.asarray(common_shift)[:, None, None]
        phase = (receive + cp.asarray(dz)[:, None, None] / geom.c) * (2 * np.pi * geom.f_demod)
        delta = cp.where(active, delta, -1).astype(cp.float32)
        tables_rx.append(
            cp.stack(
                (delta, cp.cos(phase).astype(cp.float32), cp.sin(phase).astype(cp.float32), cp.zeros_like(delta)),
                axis=-1,
            )
        )
        slab_sizes.append(cp.asnumpy(delta.max(axis=(1, 2))).clip(0, None))
        za = z[anchor_id[::slab], None, None]
        steer = (za * np.cos(angles) + u[:, None] * np.sin(angles)) / geom.c
        sample = (steer + za / geom.c - starts) * geom.fs + (z[::slab, None, None] - za) * (2 * geom.fs / geom.c)
        phase = steer * (2 * np.pi * geom.f_demod)
        tx = np.stack((sample, np.cos(phase), np.sin(phase), np.zeros_like(sample)), axis=-1)
        anchors.append(cp.asarray(tx, dtype=cp.float32))
    counts = [
        int(np.ceil(max(v[first : first + slab].max() for v in slab_sizes) / step)) + 2
        for first in range(0, len(z), slab)
    ]

    def reconstruct(raw):
        nt = raw[0].shape[-1]
        packed = _pack(raw)
        planes = []
        seconds = []
        for config, v in enumerate((x, y)):
            entries = len(v) * nk * na
            plane = cp.empty((entries, nt), cp.complex64)
            second = cp.empty_like(plane)
            angle_plane(
                (entries, (nt + 127) // 128),
                (128,),
                (packed[config], *plan[config][:2], plane, *map(np.int32, (nk, nc, na, ns, nt))),
            )
            spline(
                ((len(v) * na * nt + 127) // 128,),
                (128,),
                (plane, second, upper, inv, *map(np.int32, (len(v), nk, na, nt, nt))),
            )
            planes.append(plane)
            seconds.append(second)
        out = cp.zeros(tuple(map(len, grid)), cp.float32)
        for first in range(0, len(z), slab):
            depth = min(slab, len(z) - first)
            nq = counts[first // slab]
            channels = []
            for data, tx in zip(packed, anchors, strict=True):
                channels.append(_delay_table(channel, data, tx, first // slab, nq, step))
            finish(
                (depth * len(x) * len(y), (nt + 127) // 128),
                (128,),
                (
                    *channels,
                    *planes,
                    *seconds,
                    tables_rx[0],
                    plan[0][2],
                    tables_rx[1],
                    plan[1][2],
                    out,
                    *map(np.int32, (len(x), len(z), len(y), nc, na, nt, first, nq, nk)),
                    np.float32(1 / step),
                    np.int32(1),  # Cubic-spline interpolation of the reference planes.
                ),
            )
        return out

    return reconstruct


class HybridDmasWorkspace:
    """Approximate frame-mean DMAS-CCF-ACF for a fixed acquisition and grid.

    The tables are built once; the output matches
    ``ensemble_pd_from_channels(method="dmas")`` approximately.

    Parameters
    ----------
    channel_shape
        `(samples, channels, angles, frames)` of the RC and CR inputs.
    angles
        Steering angles in radians, shared by RC and CR.
    t_start
        First sample time in seconds, scalar or one value per angle.
    grid
        Coordinate vectors `(x, z, y)` in meters; depth must be nondecreasing.
    geom
        RCA geometry.
    frame_chunk
        Frames per batch, which bounds the GPU memory of the delay tables.

    Raises
    ------
    ValueError
        `frame_chunk` is not positive, or the geometry is invalid.
    """

    # Half-sample delay-table step and depth-slab size, fixed by the method.
    _STEP = 0.5
    _SLAB = 16

    def __init__(
        self,
        channel_shape: tuple[int, ...],
        angles: NDArray[np.floating],
        t_start: float | NDArray[np.floating],
        grid: tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
        geom: RCAGeometry,
        *,
        frame_chunk: int = 128,
    ) -> None:
        if index(frame_chunk) < 1:
            raise ValueError("DMAS frame chunk must be positive")
        self._shape = tuple(channel_shape)
        self._chunk = int(frame_chunk)
        self._grid_shape = tuple(len(axis) for axis in grid)
        self._reconstruct = _prepare(
            self._shape, grid, geom, np.asarray(angles), t_start, self._STEP, self._SLAB, _cuda_module()
        )

    def reconstruct(self, rc: cp.ndarray, cr: cp.ndarray) -> cp.ndarray:
        """Return the frame-mean response.

        Parameters
        ----------
        rc, cr
            Complex64 CuPy channel ensembles of shape `channel_shape`.

        Returns
        -------
        cupy.ndarray
            Float32 response with shape `(nx, nz, ny)`.

        Raises
        ------
        ValueError
            An input shape differs from `channel_shape`.
        """
        if rc.shape != self._shape or cr.shape != self._shape:
            raise ValueError("RC and CR must match the workspace channel shape")
        frames = self._shape[-1]
        total = cp.zeros(self._grid_shape, cp.float64)
        for start in range(0, frames, self._chunk):
            block = (rc[..., start : start + self._chunk], cr[..., start : start + self._chunk])
            total += block[0].shape[-1] * self._reconstruct(block)
        return (total / frames).astype(cp.float32)
