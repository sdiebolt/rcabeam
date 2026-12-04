"""Accuracy of the GPU clutter filters on small synthetic IQ matrices; not a timing benchmark.

Each fixture adds tissue (three temporal factors), blood (five) and noise. The "gap" fixtures
are orthogonal with a set ratio between the third and fourth singular values; the "overlap"
fixtures are not orthogonal and use the blood model of `support.clutter_scene`. Every basis is
estimated from the mixture. The reference is a NumPy complex128 SVD that zeroes the unwanted
singular values. IQ and PD errors are relative to that reference; component errors ("B err",
"T err/B") filter each component with the mixture basis and divide by the input blood norm.
Relative errors are None when the reference is zero.
"""

import numpy as np
from rich.console import Console
from rich.table import Table

from benchmarks.common import VARIANTS, label, power, precision, relative_l2
from support.clutter_scene import ClutterScene, blood_weights

RATIOS = (10.0, 1e3, 1e5, 1e7)  # Tissue-to-blood Frobenius norm ratios.
GAPS = (2.0, 1.01, 1.000001)  # Requested sigma[2] / sigma[3], before input rounding.
RANK_START = 3  # The three tissue factors.


def _complex(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def components(rows, frames, seed, ratio, gap=None):
    """Tissue, blood and noise matrices of one fixture.

    Parameters
    ----------
    rows, frames : int
        Matrix shape.
    seed : int
        Random seed.
    ratio : float
        Tissue-to-blood Frobenius norm ratio.
    gap : float, optional
        Ratio of the third to fourth singular values for an orthogonal fixture; None gives the
        overlapping fixture.

    Returns
    -------
    dict of numpy.ndarray
        Complex128 ``tissue``, ``blood`` and ``noise``.
    """
    rng = np.random.default_rng(seed)
    if gap is not None:
        u, _ = np.linalg.qr(_complex(rng, (rows, frames)))
        v, _ = np.linalg.qr(_complex(rng, (frames, frames)))
        values = np.empty(frames)
        values[3:] = np.geomspace(1, 1e-3, frames - 3)
        values[1:3] = (2 * gap, gap)
        values[0] = np.sqrt((ratio * np.linalg.norm(values[3:8])) ** 2 - np.sum(values[1:3] ** 2))
        return {
            name: (u[:, band] * values[band]) @ v[:, band].conj().T
            for name, band in (("tissue", slice(0, 3)), ("blood", slice(3, 8)), ("noise", slice(8, None)))
        }
    time = np.arange(frames) / ClutterScene.prf_hz
    phase = rng.uniform(-np.pi, np.pi, (3, 1))
    tissue_time = np.exp(1j * (phase + 0.35 * np.sin(2 * np.pi * np.array([1, 3, 5])[:, None] * time + phase)))
    blood_time = blood_weights(rng, frames, ClutterScene.prf_hz, ClutterScene.blood_correlation)
    blood_time += 0.2 * tissue_time[:1]
    result = {
        "tissue": _complex(rng, (rows, 3)) @ tissue_time,
        "blood": _complex(rng, (rows, 5)) @ blood_time,
        "noise": _complex(rng, (rows, frames)),
    }
    for name, amplitude in (("tissue", ratio), ("blood", 1), ("noise", 0.1)):
        result[name] *= amplitude / np.linalg.norm(result[name])
    return result


def _filter_on_gpu(variant, gpu, gpu_parts, start, stop, diagnostics):
    """Filter the mixture and, with the same basis, each component."""
    import cupy as cp

    from rcabeam.gpu_clutter import apply_temporal_filter, svd_reference, temporal_basis

    if variant.startswith("svd"):
        filtered, _, basis = svd_reference(gpu, rank_start=start, rank_stop=stop, precision=precision(variant))
    else:
        _, basis = temporal_basis(gpu, precision=precision(variant), diagnostics=diagnostics)
        filtered = apply_temporal_filter(gpu, basis, rank_start=start, rank_stop=stop)
    probes = {
        name: cp.asnumpy(apply_temporal_filter(value, basis, rank_start=start, rank_stop=stop)).astype(np.complex128)
        for name, value in gpu_parts.items()
    }
    return cp.asnumpy(filtered).astype(np.complex128), cp.asnumpy(basis).astype(np.complex128), probes


def _metrics(host, basis, probes, stored, reference, reference_parts, reference_projector, start, stop, blood_norm):
    # The same projector as the GPU, which subtracts the discarded modes when they are fewer.
    if stop - start > len(basis) - (stop - start):
        discarded = np.concatenate((basis[:, :start], basis[:, stop:]), axis=1)
        projector = np.eye(len(basis)) - discarded @ discarded.conj().T
    else:
        projector = basis[:, start:stop] @ basis[:, start:stop].conj().T
    ideal_tissue = stored["tissue"] @ projector
    metrics = {
        "iq_relative_l2": relative_l2(host, reference),
        "pd_relative_l2": relative_l2(power(host), power(reference)),
        "blood_error_over_input_blood": float(np.linalg.norm(probes["blood"] - reference_parts["blood"]) / blood_norm),
        "tissue_error_over_input_blood": float(
            np.linalg.norm(probes["tissue"] - reference_parts["tissue"]) / blood_norm
        ),
        "tissue_basis_error_over_input_blood": float(
            np.linalg.norm(ideal_tissue - reference_parts["tissue"]) / blood_norm
        ),
        "tissue_application_error_over_input_blood": float(
            np.linalg.norm(probes["tissue"] - ideal_tissue) / blood_norm
        ),
        "projector_frobenius_error": float(np.linalg.norm(projector - reference_projector)),
    }
    for name, value in stored.items():
        metrics[f"{name}_power_fraction"] = float(np.linalg.norm(probes[name]) ** 2 / np.linalg.norm(value) ** 2)
    return metrics


def evaluate(parts, *, input_dtype, metadata):
    """Errors of every variant for kept modes [3, T), [3, T // 2) and [3, 8).

    Parameters
    ----------
    parts : dict of numpy.ndarray
        From `components`.
    input_dtype : str
        Storage type of the inputs, complex64 or complex128.
    metadata : dict
        Copied into each record.

    Returns
    -------
    list of dict
        One record per kept interval.
    """
    import cupy as cp

    stored = {name: value.astype(input_dtype) for name, value in parts.items()}
    exact_sum = sum(value.astype(np.complex128) for value in stored.values())
    source = exact_sum.astype(input_dtype)
    stored = {name: value.astype(np.complex128) for name, value in stored.items()}
    blood_norm = np.linalg.norm(stored["blood"])
    u, values, vh = np.linalg.svd(source.astype(np.complex128), full_matrices=False)
    frames = source.shape[-1]
    gpu = cp.asarray(source)
    gpu_parts = {name: cp.asarray(value.astype(input_dtype)) for name, value in stored.items()}
    start = RANK_START
    results = []
    for stop in dict.fromkeys((frames, frames // 2, 8)):
        kept = values.copy()
        kept[:start], kept[stop:] = 0, 0
        reference = (u * kept) @ vh
        retained = vh.conj().T[:, start:stop]
        reference_projector = retained @ retained.conj().T
        reference_parts = {name: value @ reference_projector for name, value in stored.items()}
        record = {
            **metadata,
            "rank_start": start,
            "rank_stop": stop,
            "retained_k": stop - start,
            "input_mixing_roundoff_over_blood": float(np.linalg.norm(source - exact_sum) / blood_norm),
            "measured_tissue_blood_ratio": float(np.linalg.norm(stored["tissue"]) / blood_norm),
            "lower_sigma_ratio": float(values[start - 1] / values[start]),
            "leading_subspace_condition": float(values[0] / values[start - 1]),
            "lower_gap_over_lambda_max": float((values[start - 1] ** 2 - values[start] ** 2) / values[0] ** 2),
            "upper_gap_over_lambda_max": float((values[stop - 1] ** 2 - values[stop] ** 2) / values[0] ** 2)
            if stop < frames
            else None,
            "singular_values": values.tolist(),
            "reference_retention": {
                name: float(np.linalg.norm(reference_parts[name]) ** 2 / np.linalg.norm(value) ** 2)
                for name, value in stored.items()
            },
            "variants": {},
        }
        for variant in VARIANTS:
            diagnostics = {}
            try:
                host, basis, probes = _filter_on_gpu(variant, gpu, gpu_parts, start, stop, diagnostics)
            except (np.linalg.LinAlgError, cp.cuda.memory.OutOfMemoryError, ValueError) as error:
                # The inputs are valid, so a ValueError here means the basis was rejected as not orthonormal.
                record["variants"][variant] = {"failed": str(error), "gram_diagnostics": diagnostics}
                continue
            metrics = _metrics(
                host, basis, probes, stored, reference, reference_parts, reference_projector, start, stop, blood_norm
            )
            if any(value is not None and not np.isfinite(value) for value in metrics.values()):
                record["variants"][variant] = {"failed": "Nonfinite accuracy metric", "gram_diagnostics": diagnostics}
            else:
                record["variants"][variant] = {"metrics": metrics, "gram_diagnostics": diagnostics}
        results.append(record)
    return results


def _math_modes():
    """cuBLAS math mode and CuPy complex64 compute type, or None where CuPy does not expose them."""
    import cupy as cp
    from cupy_backends.cuda.libs import cublas

    try:
        # Private CuPy API, which may change between versions.
        from cupy._core import _routines_linalg

        compute_type = _routines_linalg.compute_type_to_str(_routines_linalg.get_compute_type(np.dtype("complex64")))
    except (ImportError, AttributeError):
        compute_type = None
    return {
        "cublas_math_mode": cublas.getMathMode(cp.cuda.device.get_cublas_handle()),
        "cupy_complex64_compute_type": compute_type,
    }


def _print(console, records):
    stops = list(dict.fromkeys(record["rank_stop"] for record in records))
    table = Table(title="Worst errors over strengths, gaps and seeds")
    for name in ("Fixture", "Method", "K", "IQ rel", "PD rel", "B err", "T err/B", "Fail"):
        table.add_column(name, justify="left" if name in ("Fixture", "Method") else "right")
    retention = Table(title="SVD128 reference retention")
    for name in ("Fixture", "K", "Blood kept", "Noise kept"):
        retention.add_column(name)
    for family in ("gap", "overlap"):
        for stop in stops:
            group = [r for r in records if r["family"] == family and r["rank_stop"] == stop]
            for variant in VARIANTS:
                successful = [r["variants"][variant]["metrics"] for r in group if "metrics" in r["variants"][variant]]
                cells = []
                for metric in (
                    "iq_relative_l2",
                    "pd_relative_l2",
                    "blood_error_over_input_blood",
                    "tissue_error_over_input_blood",
                ):
                    found = [m[metric] for m in successful if m[metric] is not None]
                    cells.append(f"{max(found):.1e}" if found else "N/A")
                fails = f"{len(group) - len(successful)}/{len(group)}"
                table.add_row(family, label(variant), str(stop - RANK_START), *cells, fails)
            ranges = []
            for name in ("blood", "noise"):
                kept = [r["reference_retention"][name] for r in group]
                ranges.append(f"{min(kept):.2%} .. {max(kept):.2%}")
            retention.add_row(family, str(stop - RANK_START), *ranges)
    console.print(table)
    console.print(retention)
    console.print("[dim]Errors are dimensionless; see the module docstring. Maxima need not share a case.[/dim]")


def run(*, input_dtype, rows=256, frames=32, seeds=3):
    """Evaluate every fixture and variant, and print the worst errors.

    Parameters
    ----------
    input_dtype : {"complex64", "complex128"}
        Storage type of the inputs.
    rows : int, default: 256
        Rows (voxels) per fixture, at least `frames`.
    frames : int, default: 32
        Columns (frames) per fixture, at least 16.
    seeds : int, default: 3
        Seeds per fixture, from 42.

    Returns
    -------
    dict
        Settings, math modes and one record per case.

    Raises
    ------
    ValueError
        Invalid arguments.
    """
    if frames < 16 or rows < frames or seeds < 1 or input_dtype not in ("complex64", "complex128"):
        raise ValueError("Require complex input, rows >= frames >= 16 and seeds >= 1")
    console = Console()
    console.print(f"Clutter accuracy | {rows} x {frames} | input {input_dtype} | {seeds} seeds")
    records = []
    for seed in range(42, 42 + seeds):
        for ratio in RATIOS:
            for gap in (*GAPS, None):
                metadata = {
                    "family": "overlap" if gap is None else "gap",
                    "seed": seed,
                    "requested_tissue_blood_ratio": ratio,
                    "requested_lower_sigma_ratio": gap,
                }
                parts = components(rows, frames, seed, ratio, gap)
                records.extend(evaluate(parts, input_dtype=input_dtype, metadata=metadata))
    _print(console, records)
    return {
        "rows": rows,
        "frames": frames,
        "input_dtype": input_dtype,
        "seeds": list(range(42, 42 + seeds)),
        **_math_modes(),
        "cases": records,
    }
