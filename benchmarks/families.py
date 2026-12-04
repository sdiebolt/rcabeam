"""Time each beamformer with SVD channel filtering on the same synthetic clutter scene.

A trial covers upload, SVD filtering, beamforming and download. One untimed warm-up run compiles
the kernels and gives the reference output that later trials must reproduce.
"""

from random import Random
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np

from benchmarks.clutter_pipeline import timed_filtered_opw
from benchmarks.common import failed, relative_l2
from rcabeam.gpu_clutter import svd_clutter_filter
from support.clutter_scene import clutter_scene
from support.gpu_monitor import TELEMETRY_KEY, monitor_gpu
from support.scene import hybrid_dmas, native_maps, target_voxels

FAMILIES = ("pipeline", "xdoppler-rc-fmas", "st-sw", "dmas")


def _opw(raw, scene, bus, repeat, rank_start, rank_stop, interpolation):
    """OPW through `benchmarks.clutter_pipeline`, which also times its stages."""
    trials = []
    for _ in range(repeat + 1):
        trial = timed_filtered_opw(
            raw,
            scene,
            bus,
            domain="channel",
            variant="svd64",
            rank_start=rank_start,
            rank_stop=rank_stop,
            interpolation=interpolation,
        )
        if failed(trial):
            return trial
        if not np.isfinite(trial.pop("power")).all():
            raise ValueError("Nonfinite PD")
        del trial["basis"]
        trials.append(trial)
    return {"grid": [len(v) for v in scene.grid], "trials": trials[1:]}


def _methods(family, scene, interpolation, frame_chunk):
    """Map each method of a family to a function of the filtered device channels."""
    grid, geom, angles = scene.grid, scene.geom, scene.angles

    def native(method):
        return lambda data: native_maps(data, grid, geom, angles, method, interpolation)[0]

    if family == "xdoppler-rc-fmas":
        return {"xdoppler": native("xdoppler"), "rc_fmas": native("rc_fmas")}
    if family == "st-sw":
        return {"conventional": native("st_sw")}
    if family == "dmas":
        return {
            "conventional": native("dmas"),
            "hybrid": lambda data: hybrid_dmas(data, grid, geom, angles, frame_chunk=frame_chunk),
        }
    raise ValueError(f"Unknown method family {family}")


def _time(method, raw, rank_start, rank_stop):
    """Run one method from host channels, returning its map and stage times in milliseconds."""
    cp.get_default_memory_pool().free_all_blocks()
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
    volume = method(filtered)
    end = perf_counter()
    return volume, ((end - begin) * 1e3, (uploaded - begin) * 1e3, (filtered_at - uploaded) * 1e3)


def _dmas_errors(volume, reference, grid):
    """Relative L2 error and peak ratio near each target, against the conventional DMAS map."""
    peaks = []
    for voxel in target_voxels(grid):
        region = tuple(slice(max(0, i - 1), i + 2) for i in voxel)
        peak = reference[region].max()
        peaks.append(float(volume[region].max() / peak) if peak else None)
    return {"relative_l2": {"response": relative_l2(volume, reference)}, "target_peak_ratios": peaks}


def run(
    *, family, grid, elements, angles, frames, repeat, rank_start, rank_stop, sampling_mode, interpolation, frame_chunk
):
    """Time the methods of one family on the clutter scene.

    Parameters
    ----------
    family : str
        One of `FAMILIES`; "pipeline" is OPW.
    grid, elements, angles, frames : int
        Scene size, see `support.clutter_scene.clutter_scene`.
    repeat : int
        Timed trials per method.
    rank_start, rank_stop : int
        Kept SVD modes.
    sampling_mode : str
        Verasonics IQ sampling mode.
    interpolation : str
        Fast-time interpolation; hybrid DMAS always uses linear.
    frame_chunk : int
        Frames per hybrid DMAS batch.

    Returns
    -------
    dict
        Trials and stage times per method, or a skipped/failed record for OPW.
    """
    scene = clutter_scene(grid, elements, angles, frames, sampling_mode=sampling_mode)
    raw = scene.channels()
    bus = cp.cuda.Device().pci_bus_id
    report = {
        "filter": "svd64",
        "sampling_mode": sampling_mode,
        "channel_shape": list(raw[0].shape),
        "rank_start": rank_start,
        "rank_stop": rank_stop,
    }
    if family == "pipeline":
        return (
            report
            | {"interpolation": interpolation}
            | _opw(raw, scene, bus, repeat, rank_start, rank_stop, interpolation)
        )
    methods = _methods(family, scene, interpolation, frame_chunk)
    warm, results = {}, {name: {"trials_ms": [], "stages_ms": {"upload_ms": [], "filter_ms": []}} for name in methods}
    order, rng = list(methods), Random(42)
    for trial in range(repeat + 1):
        rng.shuffle(order)
        for name in order:
            with monitor_gpu(bus) as samples:
                volume, (total, upload, filtering) = _time(methods[name], raw, rank_start, rank_stop)
            if trial == 0:
                if not np.isfinite(volume).all():
                    raise ValueError(f"Nonfinite {family} output for {name}")
                warm[name] = volume
                continue
            np.testing.assert_allclose(volume, warm[name], rtol=0.002, atol=0.002)
            record = results[name]
            record["trials_ms"].append(total)
            record["stages_ms"]["upload_ms"].append(upload)
            record["stages_ms"]["filter_ms"].append(filtering)
            record.setdefault(TELEMETRY_KEY, []).extend(samples)
    for name, record in results.items():
        record["median_ms"] = median(record["trials_ms"])
        if family == "dmas":
            reference = warm["conventional"].astype(np.float64)
            record.update(_dmas_errors(warm[name], reference, scene.grid))
    report = dict(report, interpolation=interpolation, methods=results)
    if family == "dmas":
        report["frame_chunk"] = frame_chunk
    return report
