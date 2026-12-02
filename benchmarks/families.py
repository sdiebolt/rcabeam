"""Benchmark channel-filtered RCA methods on identical synthetic acquisitions."""

from random import Random
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np

from rcabeam.gpu_clutter import svd_clutter_filter
from support import probe
from support.clutter_scene import clutter_scene
from support.gpu_monitor import monitor_gpu
from support.scene import TARGETS, hybrid_dmas, native_maps


def run(
    *,
    family,
    grid,
    elements,
    angles,
    frames,
    repeat,
    rank_start,
    rank_stop,
    frame_chunk=32,
    interpolation="linear",
    sampling_mode=probe.DEFAULT_MODE,
):
    scene = clutter_scene(grid, elements, angles, frames, sampling_mode=sampling_mode)
    raw = scene.channels()
    axes, geom, steering = scene.grid, scene.geom, scene.angles
    if family == "st-sw":
        methods = {"conventional": lambda data: native_maps(data, axes, geom, steering, "st_sw", interpolation)}
    elif family == "dmas":
        methods = {
            "conventional": lambda data: (native_maps(data, axes, geom, steering, "dmas", interpolation)[0],),
            "hybrid": lambda data: (hybrid_dmas(data, steering, axes, geom, frame_chunk=frame_chunk),),
        }
    elif family == "xdoppler-rc-fmas":
        methods = {
            name: lambda data, m=name: (native_maps(data, axes, geom, steering, m, interpolation)[0],)
            for name in ("xdoppler", "rc_fmas")
        }
    else:
        raise ValueError(f"Unknown filtered method family {family}")
    bus = cp.cuda.Device().pci_bus_id
    warm, trials = {}, {name: [] for name in methods}
    stages = {name: {"upload_ms": [], "filter_ms": []} for name in methods}
    rng = Random(42)
    for trial in range(repeat + 1):
        order = list(methods)
        rng.shuffle(order)
        for name in order:
            cp.get_default_memory_pool().free_all_blocks()
            with monitor_gpu(bus):
                cp.cuda.Stream.null.synchronize()
                begin = perf_counter()
                inputs = tuple(map(cp.asarray, raw))
                cp.cuda.Stream.null.synchronize()
                uploaded = perf_counter()
                filtered = svd_clutter_filter(
                    inputs, method="svd", precision="complex64", rank_start=rank_start, rank_stop=rank_stop
                )
                cp.cuda.Stream.null.synchronize()
                filtered_at = perf_counter()
                maps = methods[name](filtered)
                del inputs, filtered
                elapsed = (perf_counter() - begin) * 1000
            if trial == 0:
                if not all(np.isfinite(v).all() for v in maps):
                    raise ValueError(f"Nonfinite {family} output for {name}")
                warm[name] = maps
            else:
                for value, expected in zip(maps, warm[name], strict=True):
                    np.testing.assert_allclose(value, expected, rtol=0.002, atol=0.002)
                trials[name].append(elapsed)
                stages[name]["upload_ms"].append((uploaded - begin) * 1000)
                stages[name]["filter_ms"].append((filtered_at - uploaded) * 1000)
    results = {}
    for name, times in trials.items():
        metrics = dict(median_ms=median(times), trials_ms=times, stages_ms=stages[name])
        if family == "dmas":
            reference = warm["conventional"][0].astype(np.float64)
            norm = np.linalg.norm(reference)
            error = float(np.linalg.norm(warm[name][0] - reference) / norm) if norm else None
            metrics["relative_l2"] = {"response": error}
            peaks = []
            for point, _ in TARGETS:
                indices = [np.argmin(abs(axis - pos)) for axis, pos in zip(axes, point, strict=True)]
                region = tuple(slice(max(0, i - 1), i + 2) for i in indices)
                peak = reference[region].max()
                peaks.append(float(warm[name][0][region].max() / peak) if peak else None)
            metrics["target_peak_ratios"] = peaks
        results[name] = metrics
    report = dict(
        interpolation=interpolation,
        sampling_mode=sampling_mode,
        filter="svd64",
        methods=results,
        channel_shape=list(raw[0].shape),
        rank_start=rank_start,
        rank_stop=rank_stop,
    )
    if family == "dmas":
        report["frame_chunk"] = frame_chunk
    return report
