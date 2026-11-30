"""Uniform benchmark rows, environment capture, terminal rendering and report comparison.

Suites keep returning their detailed diagnostics. This module turns those into
flat ``Row`` records so every method is reported with the same columns.
Everything here is pure Python (no GPU needed) apart from ``environment()``.
"""

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

SCHEMA_VERSION = 2
BUDGET_MS = 400.0
# Warn when the median SM clock under load is this far below the GPU's maximum.
CLOCK_WARNING_FRACTION = 0.85
UNFILTERED, FILTERED = "unfiltered", "filtered"

RECONSTRUCTION_LABELS = {
    "opw": "OPW",
    "two_stage": "Two-stage OPW",
    "xdoppler": "XDoppler",
    "rc_fmas": "RC-FMAS",
    "st_sw": "St-SW",
    "dmas": "DMAS-CCF-ACF",
}
APPROXIMATION_LABELS = {
    "xdoppler-rc-fmas": {"xdoppler": "XDoppler", "rc_fmas": "RC-FMAS"},
    "st-sw": {"conventional": "St-SW", "one_plane": "St-SW one-plane", "two_planes": "St-SW two-plane"},
    "dmas": {"conventional": "DMAS-CCF-ACF", "hybrid": "DMAS hybrid"},
}
APPROXIMATION_ERROR = {"st-sw": "weighted_power", "dmas": "response"}


@dataclass
class Row:
    """One method in one table, from repeated trials of the same workload."""

    table: str
    method: str
    samples_ms: list[float]
    upload_ms: float | None = None
    filter_ms: float | None = None
    error: float | None = None
    error_label: str | None = None
    notes: str = ""
    status: str = "ok"
    reason: str | None = None

    @property
    def key(self) -> str:
        return f"{self.table}/{self.method}"

    @property
    def median_ms(self) -> float | None:
        return median(self.samples_ms) if self.samples_ms else None

    @property
    def compute_ms(self) -> float | None:
        """Everything but upload and filtering: allocation, beamforming, reduction, download."""
        if self.median_ms is None:
            return None
        return max(self.median_ms - (self.upload_ms or 0.0) - (self.filter_ms or 0.0), 0.0)


def _median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def _failed(table, method, record):
    status = "skipped" if "skipped" in record else "failed"
    return Row(table, method, [], status=status, reason=str(record.get(status)))


def _reconstruction_rows(suite):
    rows, trials = [], suite.get("trials", {})
    for method, label in RECONSTRUCTION_LABELS.items():
        runs = trials.get(method)
        if not runs:
            continue
        error = suite.get("two_stage_pd_relative_l2") if method == "two_stage" else None
        notes = {"st_sw": "2 interleaved subsets", "dmas": "signed response, not power"}.get(method, "")
        rows.append(
            Row(
                UNFILTERED,
                label,
                [run["total_ms"] for run in runs],
                upload_ms=_median(run.get("upload_ms") for run in runs),
                error=error,
                error_label="PD" if error is not None else None,
                notes=notes,
            )
        )
    matrix = suite.get("best_trials", {}).get("matrix")
    if matrix and "total_ms" in matrix:
        rows.append(
            Row(
                UNFILTERED,
                "mach FPM reference",
                [matrix["total_ms"]],
                upload_ms=matrix.get("upload_ms"),
                notes="different acquisition and grid",
            )
        )
    return rows


def _pipeline_rows(suite):
    rows = []
    for key, record in suite.get("results", {}).get("cases", {}).items():
        density = record.get("samples_per_wavelength")
        label = "OPW" if key == "conventional" else f"Two-stage OPW {density:g}/λ"
        if "skipped" in record or "failed" in record:
            rows.append(_failed(FILTERED, label, record))
            continue
        trials = record.get("trials", [])
        if not trials:
            continue
        stages = [t.get("stages_ms", {}) for t in trials]
        quality = record.get("quality", {})
        error = quality.get("mixture", {}).get("pd_relative_l2")
        blood = quality.get("blood", {}).get("iq_relative_l2")
        rows.append(
            Row(
                FILTERED,
                label,
                [t["total_ms"] for t in trials],
                upload_ms=_median(s.get("raw_h2d_ms") for s in stages),
                filter_ms=_median(s.get("clutter_ms") for s in stages),
                error=error,
                error_label="PD",
                notes=f"blood IQ {blood:.1%}" if blood is not None and key != "conventional" else "",
            )
        )
    return rows


def _approximation_rows(family, suite):
    rows = []
    for name, label in APPROXIMATION_LABELS.get(family, {}).items():
        record = suite.get("methods", {}).get(name)
        if not record:
            continue
        stages = record.get("stages_ms", {})
        errors = record.get("relative_l2") or {}
        reference = name == "conventional"
        error_name = APPROXIMATION_ERROR.get(family)
        notes = []
        if family == "st-sw" and not reference and errors.get("weights") is not None:
            notes.append(f"weights {errors['weights']:.1%}")
        if family == "dmas" and not reference and suite.get("frame_chunk"):
            notes.append(f"chunk {suite['frame_chunk']}")
        rows.append(
            Row(
                FILTERED,
                label,
                list(record.get("trials_ms", [])),
                upload_ms=_median(stages.get("upload_ms", [])),
                filter_ms=_median(stages.get("filter_ms", [])),
                error=errors.get(error_name) if error_name else None,
                error_label=error_name.replace("_", " ") if error_name else None,
                notes=", ".join(notes),
            )
        )
    return rows


def rows_from_suites(suites):
    """Flatten suite diagnostics into rows; suites that are absent or unrecognised are skipped."""
    rows = []
    if isinstance(suites.get("reconstruction"), dict):
        rows += _reconstruction_rows(suites["reconstruction"])
    if isinstance(suites.get("pipeline"), dict):
        rows += _pipeline_rows(suites["pipeline"])
    for family in APPROXIMATION_LABELS:
        if isinstance(suites.get(family), dict):
            rows += _approximation_rows(family, suites[family])
    # Conventional OPW comes first in the filtered table, then the rest in suite order.
    return sorted(rows, key=lambda row: (row.table != UNFILTERED, row.table == FILTERED and row.method != "OPW"))


def _nvidia_smi(*query):
    try:
        out = subprocess.run(
            ["nvidia-smi", *query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[field.strip() for field in line.split(",")] for line in out.strip().splitlines()]


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=True, cwd=Path(__file__).parent
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    """Describe the machine and software so results from different setups are not confused."""
    env = {
        "python": platform.python_version(),
        "gpu": None,
        "compute_capability": None,
        "driver": None,
        "cuda_runtime": None,
        "cupy": None,
        "max_sm_clock_mhz": None,
        "power_limit_w": None,
        "foreign_gpu_processes": [],
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    try:
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        env["gpu"] = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        env["compute_capability"] = f"{props['major']}.{props['minor']}"
        version = cp.cuda.runtime.runtimeGetVersion()
        env["cuda_runtime"] = f"{version // 1000}.{version % 1000 // 10}"
        env["cupy"] = cp.__version__
    except Exception:
        pass
    for gpu, driver, clock, limit in _nvidia_smi("--query-gpu=name,driver_version,clocks.max.sm,power.limit")[:1]:
        env["gpu"] = env["gpu"] or gpu
        env["driver"] = driver
        env["max_sm_clock_mhz"] = _number(clock)
        env["power_limit_w"] = _number(limit)
    import os

    env["foreign_gpu_processes"] = [
        f"{name} ({memory} MiB)"
        for pid, name, memory in _nvidia_smi("--query-compute-apps=pid,process_name,used_memory")
        if pid != str(os.getpid())
    ]
    return env


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def telemetry_summary(suites):
    """Median SM clock, peak power and temperature over loaded samples of all trials."""
    samples = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key.startswith("telemetry_") and isinstance(value, list):
                    samples.extend(s for s in value if isinstance(s, list) and len(s) == 4)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(suites)
    loaded = [s for s in samples if s[3] >= 50]
    if not loaded:
        return {}
    return {
        "median_sm_clock_mhz": median(s[0] for s in loaded),
        "max_power_w": max(s[1] for s in loaded),
        "max_temperature_c": max(s[2] for s in loaded),
    }


def warnings_for(env, telemetry):
    """Reasons the numbers may not reflect the GPU's capability."""
    notes = []
    clock, peak = telemetry.get("median_sm_clock_mhz"), env.get("max_sm_clock_mhz")
    if clock and peak and clock < CLOCK_WARNING_FRACTION * peak:
        notes.append(
            f"SM clock averaged {clock:.0f} MHz under load, below {CLOCK_WARNING_FRACTION:.0%} of {peak:.0f} MHz."
        )
    power, limit = telemetry.get("max_power_w"), env.get("power_limit_w")
    if power and limit and power >= 0.98 * limit:
        notes.append(f"Power reached the {limit:.0f} W limit, so clocks may have been capped.")
    if env.get("foreign_gpu_processes"):
        notes.append("Other GPU processes were running: " + ", ".join(env["foreign_gpu_processes"]) + ".")
    if env.get("git_dirty"):
        notes.append("The working tree has uncommitted changes.")
    return notes


def row_from_dict(data):
    """Rebuild a row from its JSON form, ignoring derived fields such as ``key``."""
    return Row(**{name: data[name] for name in Row.__dataclass_fields__ if name in data})


def _ms(value):
    """Whole milliseconds for large times, more digits for small workloads."""
    if value is None:
        return "—"
    return f"{value:,.0f}" if value >= 100 else f"{value:,.1f}" if value >= 10 else f"{value:,.2f}"


def _percent(value):
    return "—" if value is None else f"{value:.1%}"


def _budget(value):
    if value is None:
        return "—"
    mark = "✓" if value <= BUDGET_MS else "✗"
    return f"{mark} {value / BUDGET_MS:.1f}x"


ERROR_METRICS = {"PD": "power Doppler", "weighted power": "weighted power (St-SW)", "response": "response (DMAS)"}


def _error_cell(row):
    if row.error is None:
        return "—"
    return "ref" if row.error == 0 else _percent(row.error)


def _table(title, rows):
    """One compact table; long notes go to ``_footnotes`` so the layout survives narrow terminals."""
    filtered = any(row.filter_ms is not None for row in rows)
    table = Table(title=title, title_justify="left")
    table.add_column("Method", style="bold", min_width=8)
    table.add_column("Median ms (range)", justify="right", no_wrap=True, min_width=19)
    table.add_column("Upload", justify="right", min_width=6)
    if filtered:
        table.add_column("Filter", justify="right", min_width=6)
    table.add_column("Compute", justify="right", min_width=7)
    table.add_column("x OPW", justify="right", min_width=5)
    table.add_column(f"{BUDGET_MS:.0f} ms", justify="right", no_wrap=True)
    table.add_column("Error", justify="right", min_width=5)
    reference = next((r.median_ms for r in rows if r.method == "OPW" and r.median_ms), None)
    for row in rows:
        if row.status != "ok" or not row.samples_ms:
            table.add_row(row.method, f"{row.status}: {row.reason or ''}")
            continue
        spread = f"{_ms(row.median_ms)} ({_ms(min(row.samples_ms))}-{_ms(max(row.samples_ms))})"
        ratio = f"{row.median_ms / reference:.2f}x" if reference else "—"
        cells = [row.method, spread, _ms(row.upload_ms)]
        if filtered:
            cells.append(_ms(row.filter_ms))
        cells += [_ms(row.compute_ms), ratio, _budget(row.median_ms), _error_cell(row)]
        table.add_row(*cells)
    return table


def _footnotes(rows):
    notes = [f"{row.method}: {row.notes}" for row in rows if row.notes]
    labels = {row.error_label for row in rows if row.error not in (None, 0) and row.error_label}
    if labels:
        metrics = ", ".join(ERROR_METRICS.get(label, label) for label in sorted(labels))
        notes.append(
            f"Error: relative L2 difference from the conventional method on the same data ({metrics}); ref = reference."
        )
    return notes


def render(console: Console, report):
    """Print the header, one table per workload type and the caveats."""
    env, workload, rows = report["environment"], report["workload"], [row_from_dict(row) for row in report["rows"]]
    gpu = env.get("gpu") or "unknown GPU"
    software = " · ".join(
        text
        for text in (
            f"driver {env['driver']}" if env.get("driver") else None,
            f"CUDA {env['cuda_runtime']}" if env.get("cuda_runtime") else None,
            f"CuPy {env['cupy']}" if env.get("cupy") else None,
            f"commit {env['git_commit']}{'+dirty' if env.get('git_dirty') else ''}" if env.get("git_commit") else None,
        )
        if text
    )
    lines = [
        f"[bold]{gpu}[/bold]"
        + (f" · sm_{env['compute_capability'].replace('.', '')}" if env.get("compute_capability") else ""),
        software,
        f"{workload['elements']}+{workload['elements']} elements · {workload['angles']}+{workload['angles']} angles · "
        f"{workload['frames']} frames · grid {workload['grid_shape']} (x, z, y) · {workload['repeat']} timed trials per method",
    ]
    sampling = workload.get("sampling_mode")
    if sampling:
        lines[2] += f" · IQ {sampling}"
    mode = workload.get("interpolation", "linear")
    lines.append(
        f"interpolation: {mode}"
        + ("" if mode == "linear" else " (not filtered OPW, two-stage OPW or hybrid DMAS, which always use linear)")
    )
    telemetry = report.get("telemetry", {})
    if telemetry:
        lines.append(
            f"under load: {telemetry['median_sm_clock_mhz']:.0f} MHz"
            + (f" of {env['max_sm_clock_mhz']:.0f}" if env.get("max_sm_clock_mhz") else "")
            + f" · peak {telemetry['max_power_w']:.0f} W"
            + (f" of {env['power_limit_w']:.0f}" if env.get("power_limit_w") else "")
            + f" · {telemetry['max_temperature_c']:.0f} °C"
        )
    console.print(Panel("\n".join(line for line in lines if line), title="rcabeam benchmark", title_align="left"))
    for note in report.get("warnings", []):
        console.print(f"[yellow]Warning:[/yellow] {note}")
    unfiltered = [r for r in rows if r.table == UNFILTERED]
    filtered = [r for r in rows if r.table == FILTERED]
    if unfiltered:
        console.print(_table("Unfiltered reconstruction", unfiltered))
        for note in _footnotes(unfiltered):
            console.print(f"[dim]{note}[/dim]", highlight=False)
        console.print(
            "[dim]Host input to host output, including allocation and transfers. Nonlinear methods have different output scales.[/dim]\n"
        )
    if filtered:
        start, stop = workload["rank_start"], workload["rank_stop"]
        console.print(_table(f"Channel-filtered reconstruction (SVD, retain modes [{start}, {stop}))", filtered))
        for note in _footnotes(filtered):
            console.print(f"[dim]{note}[/dim]", highlight=False)
        console.print(
            "[dim]Includes upload, a fresh complex64 SVD filter and reconstruction, on synthetic tissue, blood and noise. "
            "Approximations are not validated on acquired data.[/dim]"
        )
    console.print(
        f"[dim]Budget: {report['targets']['frames']} frames per {BUDGET_MS:.0f} ms ({report['targets']['prf_hz']} Hz). "
        "Compute is everything except upload and filtering.[/dim]"
    )


def build_report(suites, workload, targets):
    """Assemble the strict-JSON report: suite diagnostics plus environment and uniform rows."""
    env = environment()
    telemetry = telemetry_summary(suites)
    return {
        "schema": SCHEMA_VERSION,
        "environment": env,
        "telemetry": telemetry,
        "warnings": warnings_for(env, telemetry),
        "workload": workload,
        "targets": targets,
        "rows": [asdict(row) | {"key": row.key} for row in rows_from_suites(suites)],
        "suites": suites,
    }


def compare(console: Console, before, after, *, labels=("before", "after")):
    """Print per-method timing and error changes between two reports."""
    if before.get("schema") != SCHEMA_VERSION or after.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Reports must use schema {SCHEMA_VERSION}; regenerate them with this version of benchmark.py")
    old = {row["key"]: row for row in before["rows"]}
    new = {row["key"]: row for row in after["rows"]}
    for name, report in zip(labels, (before, after), strict=True):
        env = report["environment"]
        console.print(
            f"{'before' if report is before else 'after'} = {name}: {env.get('gpu') or 'unknown GPU'} · commit {env.get('git_commit')}"
            + ("+dirty" if env.get("git_dirty") else "")
            + f" · {report['workload']['frames']} frames"
        )
    if before["environment"].get("gpu") != after["environment"].get("gpu"):
        console.print(
            "[yellow]Warning:[/yellow] the reports come from different GPUs; compare ratios, not absolute times."
        )
    # Comparing interpolation modes is a normal use, so it is reported rather than warned about.
    modes = [r["workload"].get("interpolation", "linear") for r in (before, after)]
    if modes[0] != modes[1]:
        console.print(f"interpolation: {modes[0]} -> {modes[1]}")
    sampling = [r["workload"].get("sampling_mode") for r in (before, after)]
    if sampling[0] != sampling[1]:
        console.print(f"sampling mode: {sampling[0]} -> {sampling[1]}")
    ignore = {"interpolation", "sampling_mode"}
    if {k: v for k, v in before["workload"].items() if k not in ignore} != {
        k: v for k, v in after["workload"].items() if k not in ignore
    }:
        console.print("[yellow]Warning:[/yellow] the workloads differ.")
    table = Table(title="Benchmark comparison")
    for label, justify in (
        ("Method", "left"),
        ("Before ms", "right"),
        ("After ms", "right"),
        ("Change", "right"),
        ("Error before", "right"),
        ("Error after", "right"),
    ):
        table.add_column(label, justify=justify)
    for key in new:
        if key not in old:
            continue
        a, b = (row_from_dict(r) for r in (old[key], new[key]))
        if a.median_ms is None or b.median_ms is None:
            continue
        change = (b.median_ms - a.median_ms) / a.median_ms
        style = "green" if change < -0.05 else "red" if change > 0.05 else None
        table.add_row(
            key.replace("/", ": ", 1),
            _ms(a.median_ms),
            _ms(b.median_ms),
            f"[{style}]{change:+.1%}[/{style}]" if style else f"{change:+.1%}",
            _percent(a.error),
            _percent(b.error),
        )
    console.print(table)
    console.print(
        "[dim]Changes beyond ±5% are colored; smaller differences are within typical run-to-run variation.[/dim]"
    )


def load(path):
    return json.loads(Path(path).read_text())


__all__ = ["Row", "build_report", "compare", "environment", "field", "load", "render", "rows_from_suites"]
