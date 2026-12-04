"""Turn suite results into one row per method, then print, save and compare them. Needs no GPU."""

import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from benchmarks.common import failed
from support.gpu_monitor import TELEMETRY_KEY

SCHEMA_VERSION = 4
# Warn when the median SM clock under load is this far below the GPU's maximum.
CLOCK_WARNING_FRACTION = 0.85

# Display names of the methods of each suite but the OPW pipeline.
METHOD_LABELS = {
    "xdoppler-rc-fmas": {"xdoppler": "XDoppler", "rc_fmas": "RC-FMAS"},
    "st-sw": {"conventional": "St-SW"},
    "dmas": {"conventional": "DMAS-CCF-ACF", "hybrid": "DMAS hybrid"},
}
# Suites whose methods are compared with the suite's conventional method, and on what.
ERROR_METRIC = {"dmas": "response"}


@dataclass
class Row:
    """Timings of one method's full pipeline (upload, SVD channel filter, beamforming)."""

    method: str
    samples_ms: list[float]
    upload_ms: float | None = None
    filter_ms: float | None = None
    error: float | None = None
    error_label: str | None = None
    status: str = "ok"
    reason: str | None = None

    @property
    def median_ms(self) -> float | None:
        return median(self.samples_ms) if self.samples_ms else None

    @property
    def compute_ms(self) -> float | None:
        """Everything but upload and filtering."""
        if self.median_ms is None:
            return None
        return max(self.median_ms - (self.upload_ms or 0.0) - (self.filter_ms or 0.0), 0.0)


def _median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def _pipeline_rows(suite):
    if failed(suite):
        status = "skipped" if "skipped" in suite else "failed"
        return [Row("OPW", [], status=status, reason=str(suite[status]))]
    trials = suite.get("trials", [])
    if not trials:
        return []
    stages = [t.get("stages_ms", {}) for t in trials]
    return [
        Row(
            "OPW",
            [t["total_ms"] for t in trials],
            upload_ms=_median(s.get("raw_h2d_ms") for s in stages),
            filter_ms=_median(s.get("clutter_ms") for s in stages),
            error=0.0,
            error_label="PD",
        )
    ]


def _method_rows(family, suite):
    rows = []
    error_name = ERROR_METRIC.get(family)
    for name, label in METHOD_LABELS[family].items():
        record = suite.get("methods", {}).get(name)
        if not record:
            continue
        stages = record.get("stages_ms", {})
        errors = record.get("relative_l2") or {}
        rows.append(
            Row(
                label,
                list(record.get("trials_ms", [])),
                upload_ms=_median(stages.get("upload_ms", [])),
                filter_ms=_median(stages.get("filter_ms", [])),
                error=errors.get(error_name) if error_name else None,
                error_label=error_name,
            )
        )
    return rows


def rows_from_suites(suites):
    """One row per method, conventional OPW first; unknown suites are ignored.

    Parameters
    ----------
    suites : dict
        Results of `benchmarks.families.run` by suite name.

    Returns
    -------
    list of Row
        The rows.
    """
    rows = []
    if isinstance(suites.get("pipeline"), dict):
        rows += _pipeline_rows(suites["pipeline"])
    for family in METHOD_LABELS:
        if isinstance(suites.get(family), dict):
            rows += _method_rows(family, suites[family])
    return rows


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
    """Machine and software description, so that results from different setups are not confused.

    Returns
    -------
    dict
        GPU, driver, CUDA, CuPy, clock and power limits, other GPU processes, TF32 settings and git state.
    """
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
        "math_environment": {name: os.environ.get(name) for name in ("NVIDIA_TF32_OVERRIDE", "CUPY_TF32")},
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    try:
        import cupy as cp  # Optional: the report works without a GPU.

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
    env["foreign_gpu_processes"] = [
        f"{Path(name.split()[0]).name} ({memory} MiB)"  # Process names can be whole command lines.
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
    """Median SM clock, peak power and peak temperature over the samples with at least 50% utilization.

    Parameters
    ----------
    suites : dict
        Suite results; telemetry is collected wherever it is nested.

    Returns
    -------
    dict
        The three values, or empty without loaded samples.
    """
    samples = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == TELEMETRY_KEY and isinstance(value, list):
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
    """Reasons the numbers may not reflect the GPU's capability.

    Parameters
    ----------
    env : dict
        From `environment`.
    telemetry : dict
        From `telemetry_summary`.

    Returns
    -------
    list of str
        One sentence per warning.
    """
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
    """Rebuild a row from its JSON form, ignoring unknown fields."""
    return Row(**{name: data[name] for name in Row.__dataclass_fields__ if name in data})


def _ms(value):
    """Whole milliseconds for large times, more digits for small workloads."""
    if value is None:
        return "—"
    return f"{value:,.0f}" if value >= 100 else f"{value:,.1f}" if value >= 10 else f"{value:,.2f}"


def _percent(value):
    return "—" if value is None else f"{value:.1%}"


ERROR_METRICS = {"PD": "power Doppler", "response": "response (DMAS)"}


def _error_cell(row):
    if row.error is None:
        return "—"
    return "ref" if row.error == 0 else _percent(row.error)


def _table(rows, title):
    table = Table(title=title, title_justify="left")
    table.add_column("Method", style="bold", min_width=8)
    table.add_column("Total ms (range)", justify="right", no_wrap=True, min_width=19)
    table.add_column("Upload", justify="right", min_width=6)
    table.add_column("Filter", justify="right", min_width=6)
    table.add_column("Beamform", justify="right", min_width=8)
    table.add_column("Error", justify="right", min_width=5)
    for row in rows:
        if row.status != "ok" or not row.samples_ms:
            table.add_row(row.method, f"{row.status}: {row.reason or ''}")
            continue
        spread = f"{_ms(row.median_ms)} ({_ms(min(row.samples_ms))}-{_ms(max(row.samples_ms))})"
        table.add_row(row.method, spread, _ms(row.upload_ms), _ms(row.filter_ms), _ms(row.compute_ms), _error_cell(row))
    return table


def render(console: Console, report):
    """Print the environment, the table and the notes of a report.

    Parameters
    ----------
    console : rich.console.Console
        Output.
    report : dict
        From `build_report`.
    """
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
    lines.append(f"interpolation: {mode}" + ("" if mode == "linear" else " (OPW and hybrid DMAS always use linear)"))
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
    if rows:
        start, stop = workload["rank_start"], workload["rank_stop"]
        console.print(_table(rows, f"Full pipeline with SVD channel filtering (retain modes [{start}, {stop}))"))
        labels = sorted({ERROR_METRICS.get(r.error_label, r.error_label) for r in rows if r.error_label})
        console.print(
            f"[dim]Error: relative L2 difference from the conventional method ({', '.join(labels)}). "
            "Beamform includes allocation and download.[/dim]"
        )
    targets = report["targets"]
    console.print(
        f"[dim]Target: {targets['frames']} frames per {targets['budget_ms']:.0f} ms ({targets['prf_hz']} Hz). "
        "Synthetic scene.[/dim]"
    )


def build_report(suites, workload, targets):
    """Report of suite results plus environment, telemetry, warnings and rows.

    Parameters
    ----------
    suites : dict
        Results by suite name.
    workload : dict
        Workload description.
    targets : dict
        Real-time target: ``frames``, ``prf_hz`` and ``budget_ms``.

    Returns
    -------
    dict
        JSON-serializable report.
    """
    env = environment()
    telemetry = telemetry_summary(suites)
    return {
        "schema": SCHEMA_VERSION,
        "environment": env,
        "telemetry": telemetry,
        "warnings": warnings_for(env, telemetry),
        "workload": workload,
        "targets": targets,
        "rows": [asdict(row) for row in rows_from_suites(suites)],
        "suites": suites,
    }


def compare(console: Console, before, after, *, labels=("before", "after")):
    """Print per-method timing and error changes between two reports.

    Parameters
    ----------
    console : rich.console.Console
        Output.
    before, after : dict
        Reports from `build_report`.
    labels : tuple of str, default: ("before", "after")
        Names of the reports.

    Raises
    ------
    ValueError
        A report has another schema version.
    """
    if before.get("schema") != SCHEMA_VERSION or after.get("schema") != SCHEMA_VERSION:
        raise ValueError(
            f"Reports must use schema {SCHEMA_VERSION}; regenerate them with this version of benchmarks.timing"
        )
    old = {row["method"]: row for row in before["rows"]}
    new = {row["method"]: row for row in after["rows"]}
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
            key,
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
    """Read a saved report.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON file from ``--output``.

    Returns
    -------
    dict
        The report.
    """
    return json.loads(Path(path).read_text())


__all__ = ["Row", "build_report", "compare", "environment", "load", "render", "rows_from_suites"]
