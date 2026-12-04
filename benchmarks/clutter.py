"""Compare GPU clutter filters (direct SVD and Gram eigendecomposition) in OPW pipelines.

The beamformed IQ of each scene component is first checked against a NumPy delay-and-sum on a
subset of voxels. Each filter is then timed on the beamformed IQ and on the channels and compared
with the complex128 SVD. Synthetic data only.
"""

from statistics import median
from time import perf_counter

import numpy as np
from rich.console import Console
from rich.table import Table

from benchmarks import clutter_accuracy
from benchmarks.common import failed, label, power, relative_l2, save_report, workload, workload_parser
from benchmarks.report import environment
from rcabeam import beamform_ensemble, ensemble_pd_from_channels
from rcabeam.ensemble import EnsembleTiming
from rcabeam.sim import delay_rca_channels
from support import probe
from support.clutter_scene import ClutterScene, clutter_scene
from support.gpu_monitor import TELEMETRY_KEY, monitor_gpu
from support.scene import check_volume, target_voxels

COMPONENTS = ("mixture", "tissue", "blood", "noise")


def _sampled_grid(grid):
    """Up to eight evenly spaced points per axis, plus the voxels nearest to the targets."""
    voxels = np.array(target_voxels(grid))
    return tuple(
        axis[np.unique(np.concatenate((np.linspace(0, len(axis) - 1, min(len(axis), 8), dtype=int), voxels[:, dim])))]
        for dim, axis in enumerate(grid)
    )


def _check_sampled_iq(raw, scene, grid, actual):
    """Check beamformed IQ against a NumPy delay-and-sum at the targets and corners, on a few frames."""
    points = [*target_voxels(grid), (0, 0, 0), tuple(len(axis) - 1 for axis in grid)]
    frames = sorted({0, 1, actual.shape[-1] // 2, actual.shape[-1] - 1})
    for point in points:
        voxel = tuple(np.array([axis[i]]) for axis, i in zip(grid, point, strict=True))
        for frame in frames:
            expected = sum(
                delay_rca_channels(
                    data[..., frame], scene.angles, probe.T_START_S, voxel, scene.geom, config, use_cuda=False
                ).sum()
                for data, config in zip(raw, ("RC", "CR"), strict=True)
            )
            np.testing.assert_allclose(actual[(*point, frame)], expected, rtol=0.004, atol=0.004)


def _time_opw(raw, scene, subset, iq, repeat):
    """Time OPW power Doppler without filtering, checked against the sampled IQ."""
    shape = tuple(len(axis) for axis in scene.grid)
    reference = ensemble_pd_from_channels(raw[0], raw[1], scene.angles, probe.T_START_S, scene.grid, scene.geom)
    check_volume(reference, shape)
    selection = np.ix_(*(np.searchsorted(axis, sub) for axis, sub in zip(scene.grid, subset, strict=True)))
    np.testing.assert_allclose(reference[selection], power(iq), rtol=0.002, atol=0.002)
    timings = []
    for _ in range(repeat):
        metrics: EnsembleTiming = {"raw_upload_seconds": 0.0}
        start = perf_counter()
        volume = ensemble_pd_from_channels(
            raw[0], raw[1], scene.angles, probe.T_START_S, scene.grid, scene.geom, timings=metrics
        )
        elapsed = perf_counter() - start
        np.testing.assert_allclose(volume, reference, rtol=0.002, atol=0.002)
        timings.append({"total_ms": elapsed * 1e3, "raw_h2d_ms": metrics["raw_upload_seconds"] * 1e3})
    return timings


def _modes(iq):
    """RMS, first-mode energy fraction and singular values of sampled IQ."""
    values = np.linalg.svd(iq.reshape(-1, iq.shape[-1]).astype(np.complex128), compute_uv=False)
    energy = float(np.sum(values**2))
    if energy == 0:
        raise ValueError("Empty sampled signal")
    return {
        "iq_rms": float(np.sqrt(np.mean(power(iq)))),
        "first_mode_energy_fraction": float(values[0] ** 2 / energy),
        "modes_above_0.001_peak": int(np.count_nonzero(values > values[0] * 1e-3)),
        "singular_values": values.tolist(),
    }


def _print_scene(console, diagnostics, timings):
    table = Table(title="Sampled beamformed IQ")
    for name in ("Component", "IQ RMS", "Mode 1 energy", "Modes*"):
        table.add_column(name, justify="left" if name == "Component" else "right")
    for name, row in diagnostics.items():
        table.add_row(
            name,
            f"{row['iq_rms']:.5g}",
            f"{row['first_mode_energy_fraction']:.2%}",
            str(row["modes_above_0.001_peak"]),
        )
    console.print(table)
    console.print(
        "[dim]* Singular values above 0.1% of the largest.[/dim]\nValidation passed.\n"
        f"[bold]Unfiltered OPW: {median(t['total_ms'] for t in timings):.2f} ms[/bold] (host channels to host PD)"
    )


def _print_filters(console, filtered, rank_start, rank_stop):
    table = Table(title=f"GPU filters: keep modes [{rank_start}, {rank_stop})")
    for name in ("Pipeline", "Total ms", "Filter ms", "PD err", "Tissue left", "Blood kept"):
        table.add_column(name, justify="left" if name == "Pipeline" else "right")
    for key, record in filtered.items():
        domain, variant = key.split("/")
        name = f"{'Image' if domain == 'beamformed' else 'Channel'} {label(variant)}"
        if failed(record):
            table.add_row(name, "skipped" if "skipped" in record else "failed", "-", "-", "-", "-")
            continue
        error = record.get("pd_error_vs_svd128", {}).get("relative_l2")
        retention = record["component_retention"]
        table.add_row(
            name,
            f"{median(t['total_ms'] for t in record['trials']):.2f}",
            f"{median(t['stages_ms']['clutter_ms'] for t in record['trials']):.2f}",
            "N/A" if error is None else f"{error * 100:.3g}%",
            f"{retention['tissue_power_fraction']:.3%}",
            f"{retention['blood_power_fraction']:.2%}",
        )
    console.print(table)
    console.print("[dim]PD err: relative L2 against SVD128 of the same domain. Tissue left, blood kept: power.[/dim]")
    for key, record in filtered.items():
        if failed(record):
            console.print(f"{key}: {record.get('failed', record.get('skipped'))}", markup=False)
        elif record.get("precision_warning"):
            console.print(f"Warning: {key} differs from SVD128 by more than 0.5%.")
        if record.get("gram_diagnostics", {}).get("negative_eigenvalues"):
            console.print(f"{key}: clipped {record['gram_diagnostics']['negative_eigenvalues']} negative eigenvalues.")


def run(*, grid, elements, angles, frames, repeat, rank_start, rank_stop):
    """Check the scene, then time and compare every clutter filter.

    Parameters
    ----------
    grid, elements, angles, frames : int
        Scene size, see `support.clutter_scene.clutter_scene`.
    repeat : int
        Timed trials per case.
    rank_start, rank_stop : int
        Kept SVD modes.

    Returns
    -------
    dict
        Scene diagnostics, unfiltered OPW timings and the filter records of
        `benchmarks.clutter_pipeline.compare_filters`.
    """
    # Imported here so that --help and argument errors work without a GPU.
    import cupy as cp

    from benchmarks.clutter_pipeline import compare_filters

    console = Console()
    bus = cp.cuda.Device().pci_bus_id
    scene = clutter_scene(grid, elements, angles, frames)
    subset = _sampled_grid(scene.grid)
    console.print(f"[bold]Clutter scene[/bold] | {frames} frames | {scene.prf_hz:g} Hz PRF")
    sampled = {}
    with monitor_gpu(bus) as telemetry:
        # The mixture comes last so that its channels are the only ones kept for the filter comparison.
        for component in reversed(COMPONENTS):
            raw = scene.channels(component)
            sampled[component] = beamform_ensemble(raw[0], raw[1], scene.angles, probe.T_START_S, subset, scene.geom)
            if not np.isfinite(sampled[component]).all():
                raise ValueError("Nonfinite sampled IQ")
            _check_sampled_iq(raw, scene, subset, sampled[component])
        timings = _time_opw(raw, scene, subset, sampled["mixture"], repeat)
    additivity = relative_l2(sum(sampled[name] for name in COMPONENTS[1:]), sampled["mixture"])
    if additivity is None or additivity > 5e-4:
        raise ValueError(f"Beamformed components do not add up to the mixture: {additivity}")
    diagnostics = {name: _modes(sampled[name]) for name in COMPONENTS}
    _print_scene(console, diagnostics, timings)
    cp.get_default_memory_pool().free_all_blocks()
    with console.status("Comparing GPU filters..."):
        filtered = compare_filters(
            raw, scene, sampled, subset, rank_start=rank_start, rank_stop=rank_stop, repeat=repeat, bus=bus
        )
    _print_filters(console, filtered, rank_start, rank_stop)
    return {
        "rank_start": rank_start,
        "rank_stop": rank_stop,
        "shape": [len(axis) for axis in scene.grid],
        "channel_shape": list(raw[0].shape),
        "sampled_shape": list(sampled["mixture"].shape),
        "scene": {
            "seed": scene.seed,
            "prf_hz": ClutterScene.prf_hz,
            "tissue_amplitude": ClutterScene.tissue_amplitude,
            "noise_std": ClutterScene.noise_std,
            "blood_correlation": ClutterScene.blood_correlation,
        },
        "component_additivity_relative_error": additivity,
        "diagnostics": diagnostics,
        "timings": timings,
        TELEMETRY_KEY: telemetry,
        "filtered": filtered,
    }


def main(argv=None):
    """Run the clutter-filter benchmark from the command line.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv``.

    Returns
    -------
    dict
        The report.
    """
    parser = workload_parser(__doc__)
    parser.add_argument(
        "--accuracy", action="store_true", help="also run the small filter accuracy sweep (benchmarks.clutter_accuracy)"
    )
    args = parser.parse_args(argv)
    options = workload(parser, args)
    suites = {"clutter": run(**options)}
    if args.accuracy:
        suites["clutter_accuracy"] = {
            dtype: clutter_accuracy.run(input_dtype=dtype) for dtype in ("complex64", "complex128")
        }
    report = {"environment": environment(), "suites": suites}
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
