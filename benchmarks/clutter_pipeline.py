"""Timed OPW pipelines with clutter filtering on the beamformed IQ or on the channels.

Every `VARIANTS` filter is compared with the complex128 direct SVD (SVD128) of the same domain.
"""

import gc
from time import perf_counter
from typing import Literal

import cupy as cp
import numpy as np

from benchmarks.common import VARIANTS, failed, power, precision, relative_l2
from rcabeam.clutter import _rank_interval
from rcabeam.gpu import OpwWorkspace
from rcabeam.gpu_clutter import _mean_power, apply_temporal_filter, filtered_power, svd_reference, temporal_basis
from support import probe
from support.gpu_monitor import TELEMETRY_KEY, monitor_gpu

# Optimized filters further than this from SVD128 get a precision warning.
PRECISION_LIMIT = 0.005


def _filtered_opw(
    pool,
    raw,
    scene,
    *,
    domain: Literal["beamformed", "channel"],
    variant,
    rank_start,
    rank_stop,
    interpolation="linear",
):
    """Upload, filter, beamform and reduce to power Doppler, timing each stage.

    Peak bytes count CuPy pool allocations only, not driver or cuBLAS workspaces.
    """
    if domain not in ("beamformed", "channel") or variant not in VARIANTS:
        raise ValueError("Unknown filter domain or variant")
    start, stop = _rank_interval(raw[0].shape[-1], rank_start, rank_stop)
    peak_bytes = 0

    def allocate(size):
        nonlocal peak_bytes
        memory = pool.malloc(size)
        peak_bytes = max(peak_bytes, pool.used_bytes())
        return memory

    stages, details, diagnostics = {}, {}, {}
    stream = cp.cuda.Stream.null
    stream.synchronize()
    begin = previous = perf_counter()

    def mark(name):
        nonlocal previous
        stream.synchronize()
        now = perf_counter()
        stages[name] = now - previous
        previous = now

    def filter_data(source, *, power_only):
        if variant.startswith("svd"):
            result, values, basis = svd_reference(
                source, rank_start=start, rank_stop=stop, timings=details, precision=precision(variant)
            )
            if power_only:
                result = _mean_power(result, axis=-1)
        else:
            values, basis = temporal_basis(
                source, precision=precision(variant), timings=details, diagnostics=diagnostics
            )
            pool.free_all_blocks()
            apply_begin = perf_counter()
            if power_only:
                result = filtered_power(source, basis, rank_start=start, rank_stop=stop)
            else:
                result = apply_temporal_filter(source, basis, rank_start=start, rank_stop=stop)
            stream.synchronize()
            details["application_seconds"] = perf_counter() - apply_begin
        return result, values, basis

    with cp.cuda.using_allocator(allocate):
        gpu = tuple(cp.asarray(array) for array in raw)
        mark("raw_h2d_seconds")
        if domain == "channel":
            gpu, values, basis = filter_data(gpu, power_only=False)
            pool.free_all_blocks()
            mark("clutter_seconds")
        workspace = OpwWorkspace(
            raw[0].shape, scene.angles, probe.T_START_S, scene.grid, scene.geom, interpolation=interpolation
        )
        mark("workspace_seconds")
        workspace.pack(gpu[0], gpu[1])
        mark("packing_seconds")
        iq = workspace.reconstruct()
        del workspace, gpu
        pool.free_all_blocks()
        mark("beamforming_seconds")
        if domain == "beamformed":
            pd, values, basis = filter_data(iq, power_only=True)
            del iq
            pool.free_all_blocks()
            mark("clutter_seconds")
        else:
            pd = _mean_power(iq, axis=-1)
            del iq
            mark("power_seconds")
        host = cp.asnumpy(pd)
        del pd
        mark("pd_d2h_seconds")
        total = perf_counter() - begin
        host_basis, host_values = cp.asnumpy(basis), cp.asnumpy(values)
        del basis, values
    pool.free_all_blocks()
    return {
        "power": host,
        "basis": host_basis,
        "singular_values": host_values.tolist(),
        "total_ms": total * 1e3,
        "stages_ms": {k.removesuffix("_seconds") + "_ms": v * 1e3 for k, v in stages.items()},
        "decomposition_ms": {k.removesuffix("_seconds") + "_ms": v * 1e3 for k, v in details.items()},
        "gram_diagnostics": diagnostics,
        "peak_cupy_bytes": peak_bytes,
        "projector_modes": min(stop - start, raw[0].shape[-1] - (stop - start)) if variant.startswith("gram") else None,
    }


def filtered_opw(*args, **kwargs):
    """Run `_filtered_opw` on a private CuPy pool that is emptied even when it fails.

    CuPy never returns a dropped pool's blocks to the driver, so without this an out-of-memory
    pipeline would leak everything it had allocated. The traceback is dropped before the pool is
    emptied because its frames still reference the arrays.
    """
    pool = cp.cuda.MemoryPool()
    try:
        return _filtered_opw(pool, *args, **kwargs)
    except (cp.cuda.memory.OutOfMemoryError, np.linalg.LinAlgError) as error:
        failure = error.with_traceback(None)
    gc.collect()
    pool.free_all_blocks()
    raise failure


def timed_filtered_opw(raw, scene, bus, *, domain, variant, rank_start, rank_stop, interpolation="linear"):
    """`filtered_opw` with GPU telemetry, or a record saying why it could not run.

    Parameters
    ----------
    raw : tuple of numpy.ndarray
        RC and CR channel data.
    scene : support.clutter_scene.ClutterScene
        Geometry of the data.
    bus : str
        PCI bus ID of the GPU.
    domain : {"beamformed", "channel"}
        Where the clutter filter is applied.
    variant : str
        One of `VARIANTS`.
    rank_start, rank_stop : int
        Kept SVD modes.
    interpolation : {"nearest", "linear", "cubic"}, default: "linear"
        Fast-time interpolation of the beamformer.

    Returns
    -------
    dict
        Timings, power, basis and telemetry, or ``{"skipped": ...}`` without enough memory, or
        ``{"failed": ...}`` when a complex64 decomposition fails.
    """
    try:
        with monitor_gpu(bus) as samples:
            result = filtered_opw(
                raw,
                scene,
                domain=domain,
                variant=variant,
                rank_start=rank_start,
                rank_stop=rank_stop,
                interpolation=interpolation,
            )
    except cp.cuda.memory.OutOfMemoryError:
        cp.get_default_memory_pool().free_all_blocks()
        return {"skipped": "insufficient GPU memory"}
    except np.linalg.LinAlgError as error:
        if precision(variant) == "complex128":
            raise
        return {"failed": str(error)}
    result[TELEMETRY_KEY] = samples
    return result


def _power_error(actual, expected):
    peak = np.max(np.abs(expected))
    return {
        "relative_l2": relative_l2(actual.astype(np.float64), expected),
        "peak_relative_max": float(np.max(np.abs(actual - expected)) / peak) if peak else None,
    }


def _imprecise(error):
    return any(value is not None and value > PRECISION_LIMIT for value in error.values())


def component_retention(basis, sampled, rank_start, rank_stop):
    """Fraction of each component's power kept by the filter of a basis.

    Parameters
    ----------
    basis : numpy.ndarray
        Temporal (frames, frames) basis.
    sampled : dict of numpy.ndarray
        Beamformed ``tissue``, ``blood`` and ``noise`` IQ.
    rank_start, rank_stop : int
        Kept modes.

    Returns
    -------
    dict
        ``{component}_power_fraction`` values.
    """
    kept = basis[:, rank_start:rank_stop].astype(np.complex128)
    projector = kept @ kept.conj().T
    return {
        f"{name}_power_fraction": float(np.sum(power(sampled[name] @ projector)) / np.sum(power(sampled[name])))
        for name in ("tissue", "blood", "noise")
    }


def compare_filters(raw, scene, sampled, sample_grid, *, rank_start, rank_stop, repeat, bus):
    """Time every domain and variant in shuffled order and compare each with SVD128.

    Parameters
    ----------
    raw : tuple of numpy.ndarray
        RC and CR mixture channel data.
    scene : support.clutter_scene.ClutterScene
        Geometry of the data.
    sampled : dict of numpy.ndarray
        Beamformed ``mixture``, ``tissue``, ``blood`` and ``noise`` IQ on `sample_grid`.
    sample_grid : tuple of numpy.ndarray
        Subset of the scene grid used to check the SVD128 power.
    rank_start, rank_stop : int
        Kept SVD modes.
    repeat : int
        Timed trials per case, after one validation run.
    bus : str
        PCI bus ID of the GPU.

    Returns
    -------
    dict
        Records by ``"{domain}/{variant}"``.
    """
    cases = [(domain, variant) for domain in ("beamformed", "channel") for variant in VARIANTS]
    records, references = {}, {}
    selection = np.ix_(*(np.searchsorted(a, b) for a, b in zip(scene.grid, sample_grid, strict=True)))
    kwargs = dict(rank_start=rank_start, rank_stop=rank_stop)

    for domain, variant in cases:
        key = f"{domain}/{variant}"
        result = timed_filtered_opw(raw, scene, bus, domain=domain, variant=variant, **kwargs)
        if failed(result):
            records[key] = result
            continue
        if not np.isfinite(result["power"]).all():
            raise ValueError("Nonfinite filtered PD")
        if precision(variant) == "complex128":
            retained = result["basis"][:, rank_start:rank_stop]
            expected = power((sampled["mixture"] @ retained) @ retained.conj().T)
            np.testing.assert_allclose(result["power"][selection], expected, rtol=0.005, atol=0.005)
        references[key] = result["power"]
        records[key] = {
            "singular_values": result["singular_values"],
            "gram_diagnostics": result["gram_diagnostics"],
            "component_retention": component_retention(result["basis"], sampled, rank_start, rank_stop),
            "trials": [],
        }
        direct = f"{domain}/svd128"
        if direct in references:
            error = _power_error(result["power"], references[direct])
            records[key]["pd_error_vs_svd128"] = error
            records[key]["precision_warning"] = _imprecise(error)
            if variant == "gram128":
                np.testing.assert_allclose(result["power"], references[direct], rtol=0.005, atol=0.005)
        del result
    rng = np.random.default_rng(42)
    for _ in range(repeat):
        for index in rng.permutation(len(cases)):
            domain, variant = cases[index]
            key = f"{domain}/{variant}"
            if failed(records[key]):
                continue
            result = timed_filtered_opw(raw, scene, bus, domain=domain, variant=variant, **kwargs)
            if failed(result):
                records[key] = result
                references.pop(key, None)
                continue
            np.testing.assert_allclose(result["power"], references[key], rtol=0.002, atol=0.002)
            direct = f"{domain}/svd128"
            if direct in references:
                result["pd_error_vs_svd128"] = _power_error(result["power"], references[direct])
                records[key]["precision_warning"] |= _imprecise(result["pd_error_vs_svd128"])
            del result["power"], result["basis"]
            records[key]["trials"].append(result)
    return records
