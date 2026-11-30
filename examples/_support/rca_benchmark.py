"""All-method reconstruction suite with the historical common-phase reference.

Returns diagnostics only; ``benchmark.py`` renders every suite uniformly.
"""

from dataclasses import asdict, dataclass
from random import Random
from time import perf_counter

import numpy as np
from rich.console import Console

from rcabeam import ensemble_pd_from_channels
from rcabeam.sim import delay_rca_channels

from . import probe
from .gpu_monitor import monitor_gpu
from .scene import METHODS, TARGETS, ensemble_scene
from .scene import check_volume as _check_volume
from .scene import two_stage_power as _two_stage_power

console = Console()
REPEAT = 3


@dataclass(frozen=True)
class Timing:
    """Total and raw-upload times from the same completed trial."""

    total_ms: float
    upload_ms: float


def _check_opw(raw, angles, grid, geom, power, interpolation="linear"):
    """Check targets and boundary voxels against independent NumPy channel DAS."""
    points = [
        tuple(int(np.argmin(abs(axis - coord))) for axis, coord in zip(grid, point, strict=True))
        for point, _ in TARGETS
    ] + [(0, 0, 0), tuple(len(axis) - 1 for axis in grid)]
    for point in points:
        x, z, y = (np.array([axis[i]]) for axis, i in zip(grid, point, strict=True))
        iq = sum(
            delay_rca_channels(
                data[..., 0], angles, 2e-6, (x, z, y), geom, config, use_cuda=False, interpolation=interpolation
            ).sum()
            for data, config in zip(raw, ("RC", "CR"), strict=True)
        )
        np.testing.assert_allclose(power[point], abs(iq) ** 2, rtol=0.004, atol=0.004)


def _matrix_reference(grid, geom, frames, nsamp, bus, repeat=REPEAT):
    """Keep the existing streaming FPM timing boundary and paired best-trial result."""
    try:
        import mach  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "mach":
            raise
        return None
    from .matrix_benchmark import benchmark_matrix_ensemble

    lateral = (np.arange(94) - 46.5) * 96e-6
    with monitor_gpu(bus):
        volume, elapsed, _, upload = benchmark_matrix_ensemble(
            (lateral, grid[1], lateral),
            TARGETS,
            side=32,
            steering=np.deg2rad(np.array([[0, 0], [-3, 0], [3, 0], [0, -3], [0, 3]])),
            frames=frames,
            pitch=0.1e-3,
            nsamp=nsamp,
            t_start=2e-6,
            fs=geom.fs,
            f0=geom.f_demod,
            c=geom.c,
            repeat=repeat,
            bandwidth_hz=probe.BANDWIDTH_HZ,
        )
    _check_volume(volume, (94, len(grid[1]), 94))
    return Timing(elapsed * 1e3, upload * 1e3)


def main(
    *,
    grid=80,
    elements=80,
    angles=16,
    frames=200,
    repeat=REPEAT,
    interpolation="linear",
    sampling_mode=probe.DEFAULT_MODE,
):
    """Run every method; retain the historical paired best-of timing summary."""
    if min(grid, elements, angles, repeat) < 1 or frames < 2:
        raise ValueError("Positive dimensions/repeats and at least two frames required")
    import cupy as cp

    bus = cp.cuda.Device().pci_bus_id
    with console.status("Simulating shared acquisition…"):
        raw, steering, axes, geom = ensemble_scene(grid, elements, angles, frames, sampling_mode)
    shape = tuple(len(axis) for axis in axes)
    references = {}
    timings = {}
    trials = {method: [] for method in METHODS}

    def run(method, metrics):
        if method == "two_stage":
            return _two_stage_power(raw, steering, axes, geom, metrics)
        return ensemble_pd_from_channels(
            raw[0], raw[1], steering, 2e-6, axes, geom, method=method, timings=metrics, interpolation=interpolation
        )

    with console.status("Warming up…") as status:
        for method, name in METHODS.items():
            status.update(f"Warm-up and validation: {name}")
            with monitor_gpu(bus):
                references[method] = run(method, {})
            _check_volume(references[method], shape)
            cp.get_default_memory_pool().free_all_blocks()
        _check_opw(raw, steering, axes, geom, references["opw"], interpolation)
        norm = np.linalg.norm(references["opw"].astype(np.float64))
        if norm == 0:
            raise ValueError("The OPW reference is empty")
        power_error = np.linalg.norm(references["two_stage"].astype(np.float64) - references["opw"]) / norm
        rng = Random(42)
        for trial in range(repeat):
            order = list(METHODS)
            rng.shuffle(order)
            for method in order:
                status.update(f"Trial {trial + 1}/{repeat}: {METHODS[method]}")
                metrics = {}
                cp.cuda.Stream.null.synchronize()
                with monitor_gpu(bus) as telemetry:
                    start = perf_counter()
                    volume = run(method, metrics)
                    elapsed = perf_counter() - start
                _check_volume(volume, shape)
                np.testing.assert_allclose(volume, references[method], rtol=0.002, atol=0.002)
                timing = Timing(elapsed * 1e3, metrics["raw_upload_seconds"] * 1e3)
                trials[method].append(
                    {
                        **asdict(timing),
                        "stages_seconds": metrics,
                        "telemetry_clock_mhz_power_w_temperature_c_utilization_percent": telemetry,
                    }
                )
                if method not in timings or timing.total_ms < timings[method].total_ms:
                    timings[method] = timing
                cp.get_default_memory_pool().free_all_blocks()
        status.update("FPM reference…")
        timings["matrix"] = _matrix_reference(axes, geom, raw[0].shape[-1], raw[0].shape[0], bus, repeat)
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "stage": "unfiltered_reconstruction",
        "interpolation": interpolation,
        "sampling_mode": sampling_mode,
        "shape": list(shape),
        "channel_shape": list(raw[0].shape),
        "pci_bus_id": bus,
        "repeat": repeat,
        "timing_summary": "paired best-of warmed randomized trials",
        "best_trials": {
            name: asdict(timing) if timing else {"skipped": "Install the matrix extra"}
            for name, timing in timings.items()
        },
        "trials": trials,
        "two_stage_pd_relative_l2": float(power_error),
        "two_stage_samples_per_wavelength": 8,
        "two_stage_frame_chunk": 32,
        "matrix_reference": "Different acquisition/grid: 32x32 elements, 5 waves, 94x94x157; paired best only",
    }
