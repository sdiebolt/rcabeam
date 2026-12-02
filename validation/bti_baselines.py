"""Published alternatives to Cross-BTI and FMAS-BTI, for ``validation.bti_compare``.

- **Chen & Li, IEEE IUS 2026** ("Ultrasound backscatter tensor imaging using row-column addressed
  arrays", doi:10.1109/IUS62466.2026.11774435): no probe motion. Each acquisition (RC, CR) is turned
  into "virtual delayed channel data" by sub-plane-wave compounding (consecutive steering angles are
  summed in groups, so each group acts as a virtual transmit element along the steering axis), the
  coherence of that 2-D virtual array (their Eq. 1) gets an ellipse fit, and the two major axes are
  merged by keeping one component of each: "the y component of the RC vector and the x component of
  the CR vector are retained and combined through vector summation". The proceedings are three
  pages, simulation only, and leave details open, so this is our reconstruction, with the choices
  marked below. In particular the figure's axis labels do not settle which component of which map
  is kept, so ``components`` implements both readings.
- **Pham et al., Ultrasound Med. Biol. 2026** (doi:10.1016/j.ultrasmedbio.2026.10.002): the RCA is
  rotated by a motor and each position is acquired in RR and CC (rows transmit and receive, columns
  transmit and receive), each a linear aperture. The local coherence is the area under the spatial
  coherence function R(m) (their Eq. 1), one value per probe direction, and an ellipse fitted to the
  polar diagram gives the orientation (long axis) and the anisotropy (short over long axis).
- **Guillaumin et al. 2022**: a rotated linear probe, the Mallart-Fink coherence factor per
  direction and the same polar ellipse.

The two rotated references are ported from rca-ultrafast's benchmark. None of this belongs in
``rcabeam``: these estimators are here to be compared against.

Coordinates are ``(x, z, y)`` in meters; directions are degrees from the x axis, modulo 180.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rcabeam.sim import RCAGeometry

Components = Literal["transmit", "receive"]


def rotate_xy(positions: NDArray[np.floating], psi_deg: float) -> NDArray[np.float64]:
    """Coordinates of ``(x, z, y)`` points in the frame of a probe rotated by ``psi_deg`` about z.

    The probe's x axis points along the phantom direction ``psi_deg``.
    """
    psi = np.deg2rad(psi_deg)
    points = np.asarray(positions, dtype=np.float64)
    x, z, y = points[:, 0], points[:, 1], points[:, 2]
    return np.column_stack([x * np.cos(psi) + y * np.sin(psi), z, -x * np.sin(psi) + y * np.cos(psi)])


def delay_per_angle(
    iq: NDArray[np.complexfloating],
    angles: NDArray[np.floating],
    t_start: float,
    transmit: NDArray[np.floating],
    receive: NDArray[np.floating],
    depth: NDArray[np.floating],
    elements: NDArray[np.floating],
    geom: RCAGeometry,
    *,
    elevation: NDArray[np.floating] | None = None,
) -> NDArray[np.complex64]:
    """Delayed channels of every angle at ``P`` points, ``(P, elements, angles)``, not compounded.

    The delay model of ``rcabeam.sim``: a plane wave steered along the ``transmit`` coordinate, the
    closest-point distance to each line element along the ``receive`` coordinate (plus
    ``elevation`` for point-like elements off the imaging plane), linear interpolation and phase
    rotation back to the carrier. Samples outside the record are zero.
    """
    data = np.asarray(iq)
    samples, channels, count = data.shape
    z = np.asarray(depth, dtype=np.float64)[:, None]
    offset = np.asarray(receive, dtype=np.float64)[:, None] - np.asarray(elements, dtype=np.float64)[None, :]
    squared = z**2 + offset**2
    if elevation is not None:
        squared = squared + np.asarray(elevation, dtype=np.float64)[:, None] ** 2
    receive_delay = np.sqrt(squared) / geom.c
    steer = np.asarray(transmit, dtype=np.float64)[:, None]
    out = np.empty((len(z), channels, count), np.complex64)
    columns = np.arange(channels)[None, :]
    for m, theta in enumerate(angles):
        tau = (z * np.cos(theta) + steer * np.sin(theta)) / geom.c + receive_delay
        position = (tau - t_start) * geom.fs
        valid = (position >= 0) & (position <= samples - 1)
        lower = np.clip(np.floor(position), 0, samples - 2).astype(np.intp)
        weight = np.clip(position - lower, 0, 1).astype(np.float32)
        trace = data[:, :, m]
        delayed = (1 - weight) * trace[lower, columns] + weight * trace[lower + 1, columns]
        out[:, :, m] = delayed * np.exp(2j * np.pi * geom.f_demod * tau) * valid
    return out


# --------------------------------------------------------------------------- Chen & Li, IUS 2026
def subplane_wave_compounding(per_angle: NDArray[np.complexfloating], groups: int) -> NDArray[np.complex128]:
    """Sum the last (angle) axis in ``groups`` contiguous groups of consecutive angles."""
    data = np.asarray(per_angle)
    if not 1 <= groups <= data.shape[-1]:
        raise ValueError("groups must be between 1 and the number of angles")
    members = np.array_split(np.arange(data.shape[-1]), groups)
    return np.stack([data[..., index].sum(axis=-1) for index in members], axis=-1).astype(np.complex128)


def virtual_positions(angles: NDArray[np.floating], depth: float, groups: int) -> NDArray[np.float64]:
    """Lateral position, relative to the voxel, of each sub-plane-wave group's virtual element.

    A plane wave steered by ``theta`` reaches a voxel at depth ``z`` along the ray that left the
    surface at ``-z tan(theta)`` from it; a group is placed at its mean angle. (Our choice: the
    proceedings do not give the mapping from groups to positions.)
    """
    members = np.array_split(np.asarray(angles, dtype=np.float64), groups)
    return np.array([-depth * np.tan(group.mean()) for group in members])


def virtual_coherence(virtual: NDArray[np.complexfloating]) -> NDArray[np.float64]:
    """Coherence of the virtual array (Eq. 1 of Chen & Li), indexed by element and group lags.

    ``virtual`` is ``(L, K, E, G)``: lateral voxels, the depth window (their ``T1..T2``), receive
    elements and sub-plane-wave groups. Every pair of virtual channels gets its normalized
    correlation over the window, ``Re sum s_i conj(s_j) / sqrt(sum |s_i|^2 sum |s_j|^2)`` (the IQ form
    of their RF products), averaged over the voxels and over the pairs that share a lag. Returns
    ``(2E - 1, 2G - 1)`` indexed by ``(dE + E - 1, dG + G - 1)``.
    """
    data = np.asarray(virtual, dtype=np.complex128)
    voxels, window, elements, groups = data.shape
    energy = np.sum(np.abs(data) ** 2, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(energy > 0, data / np.sqrt(energy), 0)
    flat = unit.reshape(voxels * window, elements * groups)
    pairs = np.real(flat.T @ flat.conj()) / voxels
    element, group = np.divmod(np.arange(elements * groups), groups)
    rows = (element[:, None] - element[None, :] + elements - 1).ravel()
    columns = (group[:, None] - group[None, :] + groups - 1).ravel()
    total = np.zeros((2 * elements - 1, 2 * groups - 1))
    count = np.zeros_like(total)
    np.add.at(total, (rows, columns), pairs.ravel())
    np.add.at(count, (rows, columns), 1)
    return total / count


def mode_map(
    coherence: NDArray[np.floating], pitch: float, group_spacing: float, config: Literal["RC", "CR"]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Physical lags ``(dx, dy)`` in meters and values of one mode's coherence map, flattened.

    Element lags lie along the receive axis (x for RC, y for CR), group lags along the steering axis.
    """
    elements, groups = (coherence.shape[0] + 1) // 2, (coherence.shape[1] + 1) // 2
    receive, steer = np.meshgrid(
        np.arange(-elements + 1, elements) * pitch, np.arange(-groups + 1, groups) * group_spacing, indexing="ij"
    )
    dx, dy = (receive, steer) if config == "RC" else (steer, receive)
    return dx.ravel(), dy.ravel(), np.asarray(coherence, dtype=np.float64).ravel()


def ellipse_axis(
    dx: NDArray[np.floating], dy: NDArray[np.floating], values: NDArray[np.floating], *, radius: float | None = None
) -> float:
    """Major-axis direction in ``[0, 180)`` degrees of the ellipse fitted to a coherence map.

    The fit is the moment ellipse of the positive coherence (``max(R, 0)`` weights), over the whole
    map or within ``radius`` meters of lag 0. (Our choice: the proceedings say only that an ellipse is
    fitted to the map's spatial distribution.)
    """
    weight = np.clip(np.nan_to_num(np.asarray(values, dtype=np.float64)), 0, None)
    if radius is not None:
        weight = weight * (np.hypot(dx, dy) <= radius)
    if not weight.any():
        return float("nan")
    xx, xy, yy = np.sum(weight * dx * dx), np.sum(weight * dx * dy), np.sum(weight * dy * dy)
    _, vectors = np.linalg.eigh(np.array([[xx, xy], [xy, yy]]))
    return float(np.rad2deg(np.arctan2(vectors[1, 1], vectors[0, 1])) % 180)


def vector_sum(phi_rc: float, phi_cr: float, components: Components = "transmit") -> float:
    """Merge the RC and CR major axes as Chen & Li do: one component from each, summed.

    Each axis is the unit vector at its angle in ``[0, 180)``. ``"transmit"`` keeps the component of
    each map along its own steering axis (y for RC, x for CR): with rcabeam's conventions, RC rows
    transmit plane waves steered in y, which reads their "y component of the RC vector" literally.
    ``"receive"`` keeps the components along the receive axes instead. With their Fig. 2 values,
    RC at 86.92 deg and CR at 65.50 deg, ``"transmit"`` gives their 67.45 deg vector. In our
    simulations each map's major axis stays within a few degrees of its receive axis, so the
    orientation comes from the small tilts of the two maps; ``"receive"`` then returns about 45 or
    135 degrees whatever the fibers, and ``"transmit"`` reproduces their sparse-phantom result.
    """
    a, b = np.deg2rad(phi_rc % 180), np.deg2rad(phi_cr % 180)
    x, y = (np.cos(b), np.sin(a)) if components == "transmit" else (np.cos(a), np.sin(b))
    return float(np.rad2deg(np.arctan2(y, x)) % 180)


def chen_li_orientation(
    rc_per_angle: NDArray[np.complexfloating],
    cr_per_angle: NDArray[np.complexfloating],
    angles: NDArray[np.floating],
    depth: float,
    pitch: float,
    *,
    groups: int = 16,
    components: Components = "transmit",
    radius: float | None = None,
) -> tuple[float, float, float]:
    """Fiber direction of one kernel by sub-plane-wave compounding and vector summation.

    ``rc_per_angle`` and ``cr_per_angle`` are ``(L, K, E, M)`` delayed channels of each angle (from
    ``delay_per_angle``). Returns ``(theta_deg, phi_rc_deg, phi_cr_deg)``.
    """
    spacing = float(np.mean(np.diff(virtual_positions(angles, depth, groups)))) if groups > 1 else 0.0
    axes = []
    for data, config in ((rc_per_angle, "RC"), (cr_per_angle, "CR")):
        coherence = virtual_coherence(subplane_wave_compounding(data, groups))
        axes.append(ellipse_axis(*mode_map(coherence, pitch, spacing, config), radius=radius))
    return vector_sum(axes[0], axes[1], components), axes[0], axes[1]


# --------------------------------------------------------------------------- rotated probes
def spatial_coherence(channels: NDArray[np.complexfloating], active: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Spatial coherence function of Pham et al. (Eq. 1) for each lateral voxel, ``(L, E)``.

    ``R(m) = N / (N - m) sum_i sum_t Re(s_i conj(s_{i+m})) / sum_i sum_t |s_i|^2`` over the ``N``
    active (contiguous) elements of each voxel and the depth window; ``channels`` is ``(L, K, E)``
    angle-compounded delayed channels, ``active`` the ``(L, E)`` receive aperture. NaN past ``N``.
    """
    voxels, _, elements = channels.shape
    out = np.full((voxels, elements), np.nan)
    for voxel in range(voxels):
        data = channels[voxel][:, active[voxel]]
        count = data.shape[1]
        if count < 2:
            continue
        energy = np.sum(np.abs(data) ** 2)
        for lag in range(count):
            products = np.real(np.sum(data[:, : count - lag] * np.conj(data[:, lag:])))
            out[voxel, lag] = count / (count - lag) * products / energy
    return out


def coherence_area(channels: NDArray[np.complexfloating], active: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Local coherence of Pham et al.: area under ``R(m)`` over its lags, divided by the largest lag."""
    coherence = spatial_coherence(channels, active)
    out = np.full(channels.shape[0], np.nan)
    for voxel in range(coherence.shape[0]):
        values = coherence[voxel, :]
        values = values[np.isfinite(values)]
        if len(values) >= 2:
            out[voxel] = np.trapezoid(values) / (len(values) - 1)
    return out


def coherence_factor(channels: NDArray[np.complexfloating], active: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Mallart-Fink coherence factor over the depth window (Guillaumin et al. 2022), ``(L,)``."""
    masked = channels * active[:, None, :]
    coherent = np.sum(np.abs(masked.sum(axis=-1)) ** 2, axis=1)
    incoherent = np.sum(np.abs(masked) ** 2, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return coherent / (active.sum(axis=-1) * incoherent)


def polar_ellipse(directions_deg: NDArray[np.floating], values: NDArray[np.floating]) -> tuple[float, float]:
    """Orientation and anisotropy from a polar diagram measured over ``[0, 180)`` degrees.

    The diagram is mirrored to 360 degrees and an origin-centred ellipse ``a x^2 + b xy + c y^2 = 1``
    is fitted by least squares, as both rotated-probe papers do. Returns the long-axis direction in
    degrees and ``1 - short / long`` (0 for an isotropic medium; Pham et al. report ``short / long``).
    """
    angle, value = np.asarray(directions_deg, dtype=np.float64), np.asarray(values, dtype=np.float64)
    keep = np.isfinite(value) & (value > 0)
    if keep.sum() < 3:
        return float("nan"), float("nan")
    phi = np.deg2rad(np.concatenate([angle[keep], angle[keep] + 180]))
    radius = np.concatenate([value[keep], value[keep]])
    x, y = radius * np.cos(phi), radius * np.sin(phi)
    a, b, c = np.linalg.lstsq(np.column_stack([x * x, x * y, y * y]), np.ones_like(x), rcond=None)[0]
    eigenvalues, vectors = np.linalg.eigh(np.array([[a, b / 2], [b / 2, c]]))
    if np.any(eigenvalues <= 0):
        return float("nan"), float("nan")
    long_axis, short_axis = 1 / np.sqrt(eigenvalues[0]), 1 / np.sqrt(eigenvalues[1])
    theta = float(np.rad2deg(np.arctan2(vectors[1, 0], vectors[0, 0])) % 180)
    return theta, float(1 - short_axis / long_axis)
