"""Full OPW pipeline timing: upload, SVD64 channel filtering, reconstruction and power Doppler.

Each trial includes a fresh basis estimation, allocation, raw H2D and PD D2H. One warm-up run
compiles the kernels before the timed trials.
"""

import os

import cupy as cp
import numpy as np
from rich.console import Console

from benchmarks.clutter_pipeline import filtered_opw
from support import probe
from support.clutter_scene import clutter_scene
from support.gpu_monitor import monitor_gpu


def _run_once(raw, scene, bus, rank_start, rank_stop):
    """One timed pipeline, or a record saying why it could not run."""
    try:
        with monitor_gpu(bus) as telemetry:
            result = filtered_opw(
                raw, scene, domain="channel", variant="svd64", rank_start=rank_start, rank_stop=rank_stop
            )
    except cp.cuda.memory.OutOfMemoryError:
        return {"skipped": "insufficient GPU memory"}
    except np.linalg.LinAlgError as error:
        return {"failed": str(error)}
    if not np.isfinite(result.pop("power")).all():
        raise ValueError("Nonfinite PD")
    result.pop("basis")
    result["singular_values"] = result["singular_values"].tolist()
    result["telemetry_clock_mhz_power_w_temperature_c_utilization_percent"] = telemetry
    return result


def run(*, grid, elements, angles, frames, repeat, rank_start, rank_stop, sampling_mode=probe.DEFAULT_MODE):
    bus = cp.cuda.Device().pci_bus_id
    with monitor_gpu(bus):
        scene = clutter_scene(grid, elements, angles, frames, sampling_mode=sampling_mode)
        raw = scene.channels()
    report = {
        "stage": "opw_channel_pipeline",
        "rank_start": rank_start,
        "rank_stop": rank_stop,
        "frames": frames,
        "prf_hz": scene.prf_hz,
        "grid": [len(v) for v in scene.grid],
        "channel_shape": list(raw[0].shape),
        "seed": scene.seed,
        "sampling_mode": sampling_mode,
        "pci_bus_id": bus,
        "filter": "svd64",
        "precision": "complex64 direct SVD, float64 PD reduction",
        "math_environment": {name: os.environ.get(name) for name in ("NVIDIA_TF32_OVERRIDE", "CUPY_TF32")},
        "cupy_version": cp.__version__,
        "trials": [],
    }
    with Console().status("Warming up and timing the full OPW pipeline..."):
        warm = _run_once(raw, scene, bus, rank_start, rank_stop)
        if "skipped" in warm or "failed" in warm:
            return report | warm
        for _ in range(repeat):
            trial = _run_once(raw, scene, bus, rank_start, rank_stop)
            if "skipped" in trial or "failed" in trial:
                return report | trial
            report["trials"].append(trial)
    return report
