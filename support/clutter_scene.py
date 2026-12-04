"""Tissue, blood and noise point-scatterer scene for clutter-filter benchmarks.

Scatterers stay in place and only their complex amplitudes vary over slow time; this is not a
flow or diffuse-tissue simulation. Each scatterer is simulated once, so the channel data of
any component is a cheap matrix product.
"""

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np

from rcabeam.sim import RCAGeometry, simulate_point
from support import probe
from support.scene import TARGETS, acquisition_geometry

Component = Literal["mixture", "tissue", "blood", "noise"]


def blood_weights(rng, frames, prf_hz, correlation, count=5):
    """Complex AR(1) amplitudes at 35-140 Hz Doppler shifts.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random source.
    frames : int
        Ensemble length.
    prf_hz : float
        Frame rate.
    correlation : float
        Lag-one correlation of the AR(1) process.
    count : int, default: 5
        Number of scatterers.

    Returns
    -------
    numpy.ndarray
        Complex128 (count, frames) weights with unit variance.
    """
    weights = (rng.standard_normal((count, frames)) + 1j * rng.standard_normal((count, frames))) / np.sqrt(2)
    for frame in range(1, frames):
        weights[:, frame] = correlation * weights[:, frame - 1] + np.sqrt(1 - correlation**2) * weights[:, frame]
    time = np.arange(frames) / prf_hz
    return weights * np.exp(2j * np.pi * np.linspace(35, 140, count)[:, None] * time)


@dataclass(frozen=True)
class ClutterScene:
    """RC/CR responses of each scatterer (`spatial`) and their slow-time amplitudes (`temporal`)."""

    spatial: tuple[np.ndarray, np.ndarray]
    temporal: np.ndarray
    points: np.ndarray
    angles: np.ndarray
    grid: tuple[np.ndarray, np.ndarray, np.ndarray]
    geom: RCAGeometry
    seed: int
    prf_hz: ClassVar[float] = 500.0
    tissue_count: ClassVar[int] = 16
    tissue_amplitude: ClassVar[float] = 20.0  # Blood amplitudes are the target amplitudes, 0.5-1.
    noise_std: ClassVar[float] = 0.05  # Per quadrature, in channel units.
    blood_correlation: ClassVar[float] = 0.9

    def channels(self, component: Component = "mixture") -> tuple[np.ndarray, np.ndarray]:
        """Channel data of one component; repeated calls give identical noise.

        Parameters
        ----------
        component : {"mixture", "tissue", "blood", "noise"}, default: "mixture"
            What to include.

        Returns
        -------
        tuple of numpy.ndarray
            RC and CR complex64 (samples, channels, angles, frames) data.

        Raises
        ------
        ValueError
            Unknown component.
        """
        if component not in ("mixture", "tissue", "blood", "noise"):
            raise ValueError("Unknown scene component")
        selected = {
            "mixture": slice(None),
            "tissue": slice(0, self.tissue_count),
            "blood": slice(self.tissue_count, None),
            "noise": slice(0, 0),
        }[component]
        result = []
        for config, spatial in enumerate(self.spatial):
            rows = spatial.reshape(-1, spatial.shape[-1])
            data = np.empty((len(rows), self.temporal.shape[-1]), dtype=np.complex64)
            rng = np.random.default_rng(self.seed + 100 + config)
            for start in range(0, len(rows), 16384):
                block = data[start : start + 16384]
                np.matmul(rows[start : start + 16384, selected], self.temporal[selected], out=block)
                if component in ("mixture", "noise"):
                    block.real += self.noise_std * rng.standard_normal(block.shape, dtype=np.float32)
                    block.imag += self.noise_std * rng.standard_normal(block.shape, dtype=np.float32)
            result.append(data.reshape((*spatial.shape[:-1], self.temporal.shape[-1])))
        return result[0], result[1]


def clutter_scene(grid_size=80, elements=80, angle_count=16, frames=200, *, seed=42, sampling_mode=probe.DEFAULT_MODE):
    """Build random tissue scatterers plus the five blood targets on the standard geometry.

    Tissue amplitudes are modulated at 1-5 Hz; blood follows `blood_weights`. Tissue and blood
    are not made orthogonal.

    Parameters
    ----------
    grid_size, elements, angle_count : int
        As in `support.scene.acquisition_geometry`.
    frames : int, default: 200
        Ensemble length, at least two.
    seed : int, default: 42
        Random seed of the scatterers and noise.
    sampling_mode : str, default: "BS100BW"
        Verasonics IQ sampling mode.

    Returns
    -------
    ClutterScene
        The scene.

    Raises
    ------
    ValueError
        Nonpositive dimensions, fewer than two frames or a negative seed.
    """
    sizes = (grid_size, elements, angle_count, frames)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in sizes) or frames < 2:
        raise ValueError("Positive integer dimensions and at least two frames are required")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    angles, grid, geom = acquisition_geometry(grid_size, elements, angle_count, sampling_mode)
    rng = np.random.default_rng(seed)
    count = ClutterScene.tissue_count
    tissue_points = rng.uniform([-3.5e-3, 4.8e-3, -3.5e-3], [3.5e-3, 11.5e-3, 3.5e-3], (count, 3))
    points = np.concatenate((tissue_points, np.array([p for p, _ in TARGETS])))
    time = np.arange(frames) / ClutterScene.prf_hz
    phase = rng.uniform(-np.pi, np.pi, (count, 1))
    modulation = np.sin(2 * np.pi * rng.uniform(1, 5, (count, 1)) * time + phase)
    tissue = ClutterScene.tissue_amplitude * (1 + 0.05 * modulation) * np.exp(1j * (phase + 0.35 * modulation))
    blood = blood_weights(rng, frames, ClutterScene.prf_hz, ClutterScene.blood_correlation, len(TARGETS))
    blood *= np.array([amp for _, amp in TARGETS])[:, None]
    temporal = np.asarray(np.concatenate((tissue, blood)), dtype=np.complex64)
    spatial = tuple(
        np.stack(
            [
                simulate_point(
                    geom,
                    angles,
                    tuple(p),
                    probe.sample_count(sampling_mode),
                    probe.T_START_S,
                    config,
                    bandwidth_hz=probe.BANDWIDTH_HZ,
                )
                for p in points
            ],
            axis=-1,
        )
        for config in ("RC", "CR")
    )
    return ClutterScene((spatial[0], spatial[1]), temporal, points, angles, grid, geom, seed)
