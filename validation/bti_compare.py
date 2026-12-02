"""Compare Cross-BTI and FMAS-BTI with the published RCA-BTI alternatives on fiber phantoms.

Methods, all on the same simulated probe (an N + N RCA at 0.2 mm pitch, 6 MHz, plane waves over
+-15 degrees; the linear probe is N elements at the same pitch):

- **Cross-BTI** and **FMAS-BTI** (``rcabeam.bti``): one RC + CR acquisition, sub-aperture
  cross-coherence on the 2-D lag plane, coherence tensor.
- **Chen & Li 2026** (``validation.bti_baselines``): the same RC + CR acquisition, sub-plane-wave
  compounding into ``--groups`` groups, per-mode ellipse and vector sum, with the components read
  as in their Fig. 2 (``vector_sum``). 16 groups of the 31 angles gave the smallest error on their
  own configuration (the sparse phantom below) among 8, 16 and 31.
- **Rotated RCA, Pham et al. 2026**: RR and CC at ``--directions`` probe rotations over 180
  degrees, coherence area, polar ellipse. With a symmetric probe CC at rotation psi is RR at
  psi - 90 degrees, so each direction is simulated once and gets two independent noise draws.
- **Rotated linear probe, Guillaumin et al. 2022**: ``--directions`` rotations, coherence factor,
  polar ellipse.

Phantoms (a disk of fibers at 6.8-8.2 mm, so its support is the same at every rotation; three
10 x 10-element kernels at 7.2, 7.5 and 7.8 mm on the probe axis):

- **sweep**: one orientation per phantom, mirrored pairs +-theta plus 0 and 90 degrees. A method
  that cannot tell +theta from -theta shows **sign flips**: estimates closer to the mirror image
  than to the truth (counted where the truth is at least 10 degrees from both axes).
- **neighbours**: the configuration of Chen & Li's Fig. 2, fibers at theta0 over the kernel and at
  theta0 + 19 and theta0 + 37 degrees on either side (26, 45 and 63 degrees for theta0 = 26), and
  its mirror image.
- **crossing**: two interleaved fiber populations at 0 and 60 degrees; a single-direction estimator
  should return the bisector (30 degrees) with a lower anisotropy.
- **sparse**: Chen & Li's own simulation, three isolated bundles of three line fibers (26 degrees
  through the kernel, 45 and 63 degrees beside it) at the middle kernel depth, and its mirror image.
  This is where their method was shown to work, so it checks our reconstruction of it.
- **isotropic**: speckle, the anisotropy floor.

Orientation errors are pooled over the sweep and neighbours phantoms (dense, tissue-like fibers) and
compared with Cross-BTI by a paired sign-flip permutation test; the sparse phantoms are reported
apart. Timing is the processing of one kernel (delays, coherence and
orientation, simulation excluded) on this machine's CPU unless ``--cuda``; transmit counts and probe
motion describe the acquisition. Same first-order simulator as ``validation.bti``, so the errors
are best-case for every method.
"""

import argparse
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table

from rcabeam.bti import BtiMethod, bti_coherence, tensor_orientation
from rcabeam.sim import RCAGeometry
from validation import bti
from validation import bti_baselines as base

CROSS, FMAS = "Cross-BTI", "FMAS-BTI"
CHEN = "Chen & Li 2026"
PHAM, LINEAR = "Rotated RCA (Pham 2026)", "Rotated linear (Guillaumin 2022)"
ORDER = (CROSS, FMAS, CHEN, PHAM, LINEAR)
OURS: dict[BtiMethod, str] = {"cross": CROSS, "fmas": FMAS}
DEFAULT_SWEEP = (0.0, 20.0, -20.0, 45.0, -45.0, 70.0, -70.0, 90.0)
MIRROR_MARGIN = 10.0  # Sign flips are counted where the truth is this far from both axes.


@dataclass(frozen=True)
class Setup:
    """Probe, acquisition and estimator settings shared by every method."""

    elements: int = 64
    angle_count: int = 31
    max_angle_deg: float = 15.0
    fibers: int = 700
    extent_m: float = 9e-3
    kernel: int = 10
    depths_m: tuple[float, ...] = (7.2e-3, 7.5e-3, 7.8e-3)
    subaperture: int = 25
    directions: int = 36
    groups: int = 16
    fnumber_rca: float = 2.0
    fnumber_linear: float = 1.5
    elevation_fwhm: float = 1e-3
    noise: float = bti.NOISE
    seed: int = 1

    @property
    def angles(self) -> NDArray[np.float64]:
        return np.deg2rad(np.linspace(-self.max_angle_deg, self.max_angle_deg, self.angle_count))

    @property
    def direction_grid(self) -> NDArray[np.float64]:
        return np.arange(self.directions) * 180.0 / self.directions

    @property
    def r_max(self) -> int:
        return min(20, self.elements // 2 - (self.subaperture - 1) // 2 - 1)


Phantom = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class Scenario:
    """One phantom: how its scatterers are drawn, the direction to score and the kernel depths.

    ``orientation`` goes to ``validation.bti.fiber_phantom``; ``builder``, when given, replaces it.
    ``depths_m`` overrides the setup's kernel depths.
    """

    name: str
    group: str
    orientation: bti.Orientation = field(compare=False)
    truth: float | None
    builder: Callable[[Setup, np.random.Generator], Phantom] | None = field(default=None, compare=False)
    depths_m: tuple[float, ...] | None = None

    def scatterers(self, setup: Setup, rng: np.random.Generator) -> Phantom:
        if self.builder is not None:
            return self.builder(setup, rng)
        return bti.fiber_phantom(
            self.orientation, setup.extent_m, bti.Z_RANGE, n_fibers=setup.fibers, rng=rng, disk=True
        )


def neighbours(theta0: float, inner_half_m: float = 1.5e-3) -> Callable[[NDArray, NDArray], NDArray]:
    """Fibers at ``theta0`` over the kernel, and rotated by 19 (x < 0) or 37 (x >= 0) degrees around it."""
    sign = 1.0 if theta0 >= 0 else -1.0

    def orientation(x: NDArray, y: NDArray) -> NDArray:
        inside = (np.abs(x) <= inner_half_m) & (np.abs(y) <= inner_half_m)
        return np.where(inside, theta0, np.where(x < 0, theta0 + sign * 19.0, theta0 + sign * 37.0))

    return orientation


def sparse_bundles(theta0: float, depth: float) -> Callable[[Setup, np.random.Generator], Phantom]:
    """Chen & Li's Fig. 2 configuration: three bundles of three parallel 4 mm line fibers at ``depth``.

    The ``theta0`` bundle crosses the kernel; bundles at ``theta0 + 19`` and ``theta0 + 37`` degrees sit
    about 2.5 mm to either side (mirrored with ``theta0``). Scatterers every quarter wavelength with 25%
    jitter along the line, 0.1 mm between lines, amplitudes 1 +- 20%.
    """
    sign = 1.0 if theta0 >= 0 else -1.0
    spacing = bti.SOUND_SPEED / bti.CENTER_HZ / 4
    bundles = (
        (theta0, 0.0, 0.0),
        (theta0 + sign * 19.0, -1.5e-3, sign * 2.0e-3),
        (theta0 + sign * 37.0, 2.5e-3, -sign * 0.5e-3),
    )

    def build(setup: Setup, rng: np.random.Generator) -> Phantom:
        along = np.arange(-2e-3, 2e-3, spacing)
        parts = []
        for theta, cx, cy in bundles:
            angle = np.deg2rad(theta)
            for line in (-1, 0, 1):
                s = along + rng.uniform(-0.25, 0.25, along.size) * spacing
                x = cx + s * np.cos(angle) - line * 0.1e-3 * np.sin(angle)
                y = cy + s * np.sin(angle) + line * 0.1e-3 * np.cos(angle)
                parts.append(np.column_stack([x, np.full_like(x, depth), y]))
        positions = np.concatenate(parts)
        return positions, 1 + 0.2 * rng.standard_normal(len(positions))

    return build


def scenarios(
    sweep: Iterable[float] = DEFAULT_SWEEP, *, extras: bool = True, middle_depth: float = 7.5e-3
) -> list[Scenario]:
    """The sweep phantoms, then the neighbours, crossing, sparse and isotropic phantoms."""
    out = [Scenario(f"fibers {theta:+g} deg", "sweep", float(theta), float(theta)) for theta in sweep]
    if extras:
        out += [
            Scenario("neighbours 26 deg", "neighbours", neighbours(26.0), 26.0),
            Scenario("neighbours -26 deg", "neighbours", neighbours(-26.0), -26.0),
            Scenario("crossing 0 + 60 deg", "crossing", (0.0, 60.0), 30.0),
            *(
                Scenario(
                    f"sparse {theta:+g} deg",
                    "sparse",
                    None,
                    theta,
                    sparse_bundles(theta, middle_depth),
                    (middle_depth,),
                )
                for theta in (26.0, -26.0)
            ),
            Scenario("isotropic", "isotropic", None, None),
        ]
    return out


def acquisition_cost(setup: Setup) -> dict[str, dict]:
    """Transmits per BTI volume and whether the probe has to move."""
    single = 2 * setup.angle_count
    return {
        CROSS: {"transmits": single, "probe_motion": False},
        FMAS: {"transmits": single, "probe_motion": False},
        CHEN: {"transmits": single, "probe_motion": False},
        PHAM: {"transmits": 2 * setup.directions * setup.angle_count, "probe_motion": True},
        LINEAR: {"transmits": setup.directions * setup.angle_count, "probe_motion": True},
    }


def record_length(setup: Setup, geom: RCAGeometry, t_start: float) -> int:
    """Samples covering every kernel voxel's echoes on every element and angle, plus the pulse."""
    half_aperture = (setup.elements - 1) / 2 * bti.PITCH_M
    kernel_half = setup.kernel / 2 * bti.PITCH_M * np.sqrt(2)
    z = max(setup.depths_m) + bti.HALF_WINDOW * geom.c / (2 * geom.fs)
    steer = np.deg2rad(setup.max_angle_deg)
    latest = (z + kernel_half * np.sin(steer) + np.hypot(z, half_aperture + kernel_half)) / geom.c
    return int(np.ceil((latest - t_start) * geom.fs)) + int(np.ceil(8 * bti.SIGMA_T * geom.fs))


def kernel_points(geom: RCAGeometry, index: NDArray[np.intp], depth: float) -> tuple[NDArray[np.float64], int]:
    """``(x, z, y)`` points of a kernel, lateral-major then depth, and its depth-window length."""
    window = depth + np.arange(-bti.HALF_WINDOW, bti.HALF_WINDOW + 1) * geom.c / (2 * geom.fs)
    x, y = np.asarray(geom.x_el)[index], np.asarray(geom.y_el)[index]
    gx, gy, gz = np.meshgrid(x, y, window, indexing="ij")
    return np.column_stack([gx.ravel(), gz.ravel(), gy.ravel()]), len(window)


def _row(scenario: Scenario, depth: float, method: str, theta: float, anisotropy: float, seconds: float) -> dict:
    truth = None if scenario.truth is None else scenario.truth % 180
    return {
        "phantom": scenario.name,
        "group": scenario.group,
        "depth_mm": round(depth * 1e3, 2),
        "method": method,
        "theta_true_deg": truth,
        "theta_deg": theta,
        "error_deg": None if truth is None or not np.isfinite(theta) else bti.angle_error(theta, truth),
        "mirror_error_deg": None if truth is None or not np.isfinite(theta) else bti.angle_error(theta, -truth),
        "anisotropy": anisotropy,
        "seconds": seconds,
    }


def _rotated_rca(
    positions: NDArray,
    amplitudes: NDArray,
    setup: Setup,
    geom: RCAGeometry,
    kernels: list,
    t_start: float,
    samples: int,
    number: int,
) -> tuple[NDArray[np.float64], float]:
    """Coherence area at each probe direction and kernel, ``(directions, kernels)``, and processing seconds."""
    radius = max(np.hypot(points[:, 0], points[:, 2]).max() for points, _ in kernels)
    deepest = max(points[:, 1].max() for points, _ in kernels)
    keep = np.abs(np.asarray(geom.y_el)) <= radius + deepest / (2 * setup.fnumber_rca) + bti.PITCH_M
    rows = np.asarray(geom.y_el)[keep]
    sub = RCAGeometry(np.asarray(geom.x_el), rows, c=geom.c, fs=geom.fs, f_demod=geom.f_demod, fnumber=None)
    values = np.zeros((2, setup.directions, len(kernels)))
    seconds = 0.0
    for j, phi in enumerate(setup.direction_grid):
        psi = float(phi) - 90.0  # RR at rotation psi measures along the probe's y axis, direction psi + 90.
        clean = bti.simulate_scatterers(
            base.rotate_xy(positions, psi), amplitudes, sub, setup.angles, samples, t_start, "RR"
        )
        for draw in range(2):  # RR and CC: the same acquisition on a symmetric probe, independent noise.
            data = bti.add_noise(clean.copy(), setup.noise, np.random.default_rng([setup.seed, number, j, draw]))
            start = time.perf_counter()
            for k, (points, window) in enumerate(kernels):
                probe = base.rotate_xy(points, psi)
                delayed = base.delay_per_angle(
                    data, setup.angles, t_start, probe[:, 2], probe[:, 2], probe[:, 1], rows, sub
                ).sum(axis=-1)
                channels = delayed.reshape(-1, window, len(rows))
                lateral = probe[::window, 2]
                active = np.abs(lateral[:, None] - rows[None, :]) <= probe[:, 1].mean() / (2 * setup.fnumber_rca)
                values[draw, j, k] = np.nanmean(base.coherence_area(channels, active))
            seconds += time.perf_counter() - start
    return values.mean(axis=0), seconds


def _rotated_linear(
    positions: NDArray,
    amplitudes: NDArray,
    setup: Setup,
    geom: RCAGeometry,
    index: NDArray[np.intp],
    t_start: float,
    samples: int,
    number: int,
) -> tuple[NDArray[np.float64], float]:
    """Coherence factor at each probe direction and kernel depth, and processing seconds."""
    line = np.asarray(geom.x_el)[index]  # The kernel's x positions, in the probe's imaging plane.
    deepest = max(setup.depths_m) + bti.HALF_WINDOW * geom.c / (2 * geom.fs)
    all_elements = np.asarray(geom.x_el)
    elements = all_elements[
        np.abs(all_elements) <= np.abs(line).max() + deepest / (2 * setup.fnumber_linear) + bti.PITCH_M
    ]
    values = np.zeros((setup.directions, len(setup.depths_m)))
    seconds = 0.0
    for j, phi in enumerate(setup.direction_grid):
        probe = base.rotate_xy(positions, float(phi))
        slab = np.abs(probe[:, 2]) < 1.5 * setup.elevation_fwhm
        data = bti.simulate_linear(
            probe[slab],
            amplitudes[slab],
            elements,
            setup.angles,
            samples,
            t_start,
            geom,
            elevation_fwhm=setup.elevation_fwhm,
            noise=setup.noise,
            rng=np.random.default_rng([setup.seed, number, j, 7]),
        )
        start = time.perf_counter()
        for k, depth in enumerate(setup.depths_m):
            window = depth + np.arange(-bti.HALF_WINDOW, bti.HALF_WINDOW + 1) * geom.c / (2 * geom.fs)
            u, z = (grid.ravel() for grid in np.meshgrid(line, window, indexing="ij"))
            delayed = base.delay_per_angle(
                data, setup.angles, t_start, u, u, z, elements, geom, elevation=np.zeros_like(u)
            ).sum(axis=-1)
            active = np.abs(line[:, None] - elements[None, :]) <= depth / (2 * setup.fnumber_linear)
            values[j, k] = np.nanmean(base.coherence_factor(delayed.reshape(len(line), len(window), -1), active))
        seconds += time.perf_counter() - start
    return values, seconds


def evaluate(
    scenario: Scenario, setup: Setup, number: int, *, references: bool = True, cuda: bool = False
) -> list[dict]:
    """Rows of every method at every kernel depth of one phantom."""
    geom = bti.probe(setup.elements)
    angles, t_start = setup.angles, bti.T_START
    samples = record_length(setup, geom, t_start)
    if scenario.depths_m is not None:
        setup = replace(setup, depths_m=scenario.depths_m)
    rng = np.random.default_rng([setup.seed, number])
    positions, amplitudes = scenario.scatterers(setup, rng)
    rc, cr = (
        bti.simulate_scatterers(
            positions, amplitudes, geom, angles, samples, t_start, config, noise=setup.noise, rng=rng
        )
        for config in ("RC", "CR")
    )
    first = setup.elements // 2 - setup.kernel // 2
    index = np.arange(first, first + setup.kernel)
    kernels = [kernel_points(geom, index, depth) for depth in setup.depths_m]
    rows = []
    for depth, (points, window) in zip(setup.depths_m, kernels, strict=True):
        depths = points[:window, 1]
        for method, name in OURS.items():
            start = time.perf_counter()
            coherence, lags = bti_coherence(
                rc,
                cr,
                angles,
                t_start,
                geom,
                index,
                index,
                depths,
                subaperture=setup.subaperture,
                method=method,
                use_cuda=cuda,
            )
            theta, fa = tensor_orientation(coherence, lags, r_max=setup.r_max)
            rows.append(_row(scenario, depth, name, theta, fa, time.perf_counter() - start))
        start = time.perf_counter()
        per_angle = []
        for data, (transmit, receive, element_set) in ((rc, bti.config_axes("RC")), (cr, bti.config_axes("CR"))):
            delayed = base.delay_per_angle(
                data,
                angles,
                t_start,
                points[:, transmit],
                points[:, receive],
                points[:, 1],
                np.asarray(getattr(geom, element_set)),
                geom,
            )
            per_angle.append(delayed.reshape(-1, window, *delayed.shape[1:]))
        theta, _, _ = base.chen_li_orientation(*per_angle, angles, depth, bti.PITCH_M, groups=setup.groups)
        rows.append(_row(scenario, depth, CHEN, theta, float("nan"), time.perf_counter() - start))
    if references:
        pham, pham_seconds = _rotated_rca(positions, amplitudes, setup, geom, kernels, t_start, samples, number)
        linear, linear_seconds = _rotated_linear(positions, amplitudes, setup, geom, index, t_start, samples, number)
        for k, depth in enumerate(setup.depths_m):
            for name, polar, seconds in ((PHAM, pham, pham_seconds), (LINEAR, linear, linear_seconds)):
                theta, anisotropy = base.polar_ellipse(setup.direction_grid, polar[:, k])
                rows.append(_row(scenario, depth, name, theta, anisotropy, seconds / len(setup.depths_m)))
    return rows


def paired_permutation_p(first: NDArray, second: NDArray, *, rounds: int = 20000, seed: int = 0) -> float:
    """Two-sided p-value of a paired sign-flip permutation test on the mean difference.

    Exact over all sign patterns up to 16 pairs; above, Monte Carlo with ``rounds`` draws and the
    ``(1 + hits) / (1 + rounds)`` estimate, which is never zero.
    """
    difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    difference = difference[np.isfinite(difference)]
    if difference.size == 0:
        return float("nan")
    observed = abs(difference.mean())
    if observed == 0:
        return 1.0
    if difference.size <= 16:
        patterns = (np.arange(2**difference.size)[:, None] >> np.arange(difference.size)) & 1
        return float(np.mean(np.abs(((1 - 2 * patterns) * difference).mean(axis=1)) >= observed - 1e-12))
    signs = np.random.default_rng(seed).choice((-1, 1), (rounds, difference.size))
    hits = np.sum(np.abs((signs * difference).mean(axis=1)) >= observed - 1e-12)
    return float((1 + hits) / (1 + rounds))


def summarize(rows: list[dict], setup: Setup) -> dict[str, dict]:
    """Per-method error statistics, sign flips, crossing result, anisotropy contrast and cost."""
    cost = acquisition_cost(setup)
    scored = [r for r in rows if r["group"] in ("sweep", "neighbours")]
    keys = sorted({(r["phantom"], r["depth_mm"]) for r in scored})

    def errors(method: str) -> NDArray[np.float64]:
        lookup = {(r["phantom"], r["depth_mm"]): r["error_deg"] for r in scored if r["method"] == method}
        return np.array([np.nan if lookup.get(key) is None else lookup[key] for key in keys], dtype=np.float64)

    reference = errors(CROSS)
    out = {}
    for method in [m for m in ORDER if any(r["method"] == m for r in rows)]:
        values = errors(method)
        finite = values[np.isfinite(values)]
        mirrored = [
            r
            for r in scored
            if r["method"] == method
            and r["error_deg"] is not None
            and MIRROR_MARGIN <= r["theta_true_deg"] % 90 <= 90 - MIRROR_MARGIN
        ]
        crossing = [
            r for r in rows if r["method"] == method and r["group"] == "crossing" and r["error_deg"] is not None
        ]
        sparse = [r for r in rows if r["method"] == method and r["group"] == "sparse" and r["error_deg"] is not None]
        sweep = [
            r["anisotropy"]
            for r in rows
            if r["method"] == method and r["group"] == "sweep" and np.isfinite(r["anisotropy"])
        ]
        isotropic = [
            r["anisotropy"]
            for r in rows
            if r["method"] == method and r["group"] == "isotropic" and np.isfinite(r["anisotropy"])
        ]
        out[method] = {
            "n": int(finite.size),
            "failed": int(values.size - finite.size),
            "mean_deg": float(finite.mean()) if finite.size else float("nan"),
            "median_deg": float(np.median(finite)) if finite.size else float("nan"),
            "p90_deg": float(np.percentile(finite, 90)) if finite.size else float("nan"),
            "max_deg": float(finite.max()) if finite.size else float("nan"),
            "p_vs_cross": float("nan") if method == CROSS else paired_permutation_p(values, reference),
            "sign_flips": int(sum(r["mirror_error_deg"] < r["error_deg"] for r in mirrored)),
            "mirror_cases": len(mirrored),
            "crossing_error_deg": float(np.mean([r["error_deg"] for r in crossing])) if crossing else float("nan"),
            "sparse_error_deg": float(np.mean([r["error_deg"] for r in sparse])) if sparse else float("nan"),
            "sparse_sign_flips": int(sum(r["mirror_error_deg"] < r["error_deg"] for r in sparse)),
            "sparse_cases": len(sparse),
            "anisotropy_fibers": float(np.mean(sweep)) if sweep else float("nan"),
            "anisotropy_isotropic": float(np.mean(isotropic)) if isotropic else float("nan"),
            "ms_per_kernel": 1e3 * float(np.median([r["seconds"] for r in rows if r["method"] == method])),
            **cost[method],
        }
    return out


def run(
    setup: Setup | None = None,
    *,
    sweep: Iterable[float] = DEFAULT_SWEEP,
    extras: bool = True,
    references: bool = True,
    cuda: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Evaluate every scenario and summarize."""
    setup = Setup() if setup is None else setup
    rows = []
    phantoms = scenarios(sweep, extras=extras)
    for number, scenario in enumerate(phantoms):
        start = time.perf_counter()
        rows += evaluate(scenario, setup, number, references=references, cuda=cuda)
        if progress:
            progress(f"{scenario.name}: done in {time.perf_counter() - start:.0f} s ({number + 1}/{len(phantoms)})")
    return {"setup": asdict(setup), "rows": rows, "summary": summarize(rows, setup)}


def _number(value: float, digits: int = 1) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _p(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def render(console: Console, report: dict) -> None:
    setup, summary = report["setup"], report["summary"]
    errors = Table(
        title=f"Orientation error in degrees, dense sweep + neighbours phantoms ({setup['elements']} + {setup['elements']} elements, "
        f"{setup['angle_count']} angles, {setup['directions']} rotations for the rotated probes)"
    )
    columns = (
        "Method",
        "n",
        "Mean",
        "Median",
        "P90",
        "Max",
        "p vs Cross",
        "Sign flips",
        "Crossing",
        "Sparse",
        "Sparse flips",
    )
    for name in columns:
        errors.add_column(name, justify="left" if name == "Method" else "right")
    for method, s in summary.items():
        errors.add_row(
            method,
            str(s["n"]),
            _number(s["mean_deg"]),
            _number(s["median_deg"]),
            _number(s["p90_deg"]),
            _number(s["max_deg"]),
            _p(s["p_vs_cross"]),
            f"{s['sign_flips']}/{s['mirror_cases']}",
            _number(s["crossing_error_deg"]),
            _number(s["sparse_error_deg"]),
            f"{s['sparse_sign_flips']}/{s['sparse_cases']}",
        )
    console.print(errors)
    cost = Table(
        title="Anisotropy (0 = isotropic; tensor FA for the 2-D maps, 1 - short/long for the rotated probes) and cost"
    )
    for name in ("Method", "Fibers", "Isotropic", "Transmits", "Probe motion", "ms / kernel"):
        cost.add_column(name, justify="left" if name == "Method" else "right")
    for method, s in summary.items():
        cost.add_row(
            method,
            _number(s["anisotropy_fibers"], 2),
            _number(s["anisotropy_isotropic"], 2),
            str(s["transmits"]),
            "yes" if s["probe_motion"] else "no",
            _number(s["ms_per_kernel"], 0),
        )
    console.print(cost)
    detail = Table(title="Per phantom: mean error over the kernel depths, degrees")
    detail.add_column("Phantom")
    methods = list(summary)
    for method in methods:
        detail.add_column(method, justify="right")
    for phantom in dict.fromkeys(r["phantom"] for r in report["rows"] if r["group"] != "isotropic"):
        cells = []
        for method in methods:
            values = [r["error_deg"] for r in report["rows"] if r["phantom"] == phantom and r["method"] == method]
            values = [v for v in values if v is not None]
            cells.append(_number(float(np.mean(values))) if values else "-")
        detail.add_row(phantom, *cells)
    console.print(detail)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--elements", type=_positive, default=Setup.elements, help="Elements per aperture.")
    parser.add_argument("--angles", type=_positive, default=Setup.angle_count, help="Plane waves over +-15 degrees.")
    parser.add_argument("--fibers", type=_positive, default=Setup.fibers)
    parser.add_argument("--subaperture", type=_positive, default=Setup.subaperture)
    parser.add_argument("--directions", type=_positive, default=Setup.directions, help="Rotations over 180 degrees.")
    parser.add_argument("--groups", type=_positive, default=Setup.groups, help="Sub-plane-wave groups (Chen & Li).")
    parser.add_argument("--sweep", type=float, nargs="*", default=list(DEFAULT_SWEEP), help="Sweep orientations.")
    parser.add_argument("--depths", type=float, nargs="*", default=[d * 1e3 for d in Setup.depths_m], help="mm.")
    parser.add_argument("--no-extras", action="store_true", help="Sweep phantoms only.")
    parser.add_argument("--no-references", action="store_true", help="Skip the rotated probes (the slow part).")
    parser.add_argument("--cuda", action="store_true", help="Time Cross-BTI with the CUDA delay kernel.")
    parser.add_argument("--seed", type=int, default=Setup.seed)
    parser.add_argument("--output", type=Path, help="Write the report as JSON.")
    args = parser.parse_args(argv)
    if args.subaperture % 2 == 0 or args.subaperture > args.elements:
        parser.error("--subaperture must be odd and at most --elements")
    if args.elements < 12:
        parser.error("--elements must be at least 12 for a 10-element kernel")
    if args.groups > args.angles:
        parser.error("--groups must be at most --angles")
    if args.directions < 3:
        parser.error("--directions must be at least 3 for the polar ellipse")
    low, high = bti.Z_RANGE[0] * 1e3 + 0.4 - 1e-9, bti.Z_RANGE[1] * 1e3 - 0.4 + 1e-9
    if not args.depths or any(not low <= d <= high for d in args.depths):
        parser.error("--depths must lie within the phantom, 7.2-7.8 mm")
    setup = Setup(
        elements=args.elements,
        angle_count=args.angles,
        fibers=args.fibers,
        subaperture=args.subaperture,
        directions=args.directions,
        groups=args.groups,
        depths_m=tuple(d * 1e-3 for d in args.depths),
        seed=args.seed,
    )
    console = Console()
    report = run(
        setup,
        sweep=args.sweep,
        extras=not args.no_extras,
        references=not args.no_references,
        cuda=args.cuda,
        progress=console.log,
    )
    render(console, report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
