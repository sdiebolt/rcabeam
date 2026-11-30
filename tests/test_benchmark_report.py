"""Uniform benchmark rows, rendering, warnings and report comparison, without a GPU."""

import importlib
import io
import json
from pathlib import Path

import pytest
from rich.console import Console


@pytest.fixture
def report_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("_support.report")


def _trial(total, upload=10.0, **extra):
    return {"total_ms": total, "upload_ms": upload, **extra}


def _suites(scale=1.0):
    case = lambda totals, **kw: {  # noqa: E731
        "trials": [{"total_ms": t * scale, "stages_ms": {"raw_h2d_ms": 20, "clutter_ms": 300}} for t in totals],
        "quality": {"mixture": {"pd_relative_l2": kw.get("pd", 0.0)}, "blood": {"iq_relative_l2": kw.get("iq")}},
        "samples_per_wavelength": kw.get("density"),
    }
    stages = {"upload_ms": [20, 22, 21], "filter_ms": [300, 310, 305]}
    return {
        "reconstruction": {
            "trials": {
                "xdoppler": [_trial(500 * scale)],
                "opw": [_trial(900 * scale), _trial(1000 * scale), _trial(950 * scale, upload=12.0)],
                "two_stage": [_trial(1000 * scale)],
            },
            "best_trials": {"matrix": {"total_ms": 3800.0, "upload_ms": 170.0}},
            "two_stage_pd_relative_l2": 0.077,
        },
        "pipeline": {
            "results": {
                "cases": {
                    "two_stage/8": case([1400], pd=0.067, iq=0.226, density=8),
                    "conventional": case([1300, 1500, 1400]),
                    "two_stage/16": {"skipped": "insufficient GPU memory", "samples_per_wavelength": 16},
                }
            }
        },
        "xdoppler-rc-fmas": {"methods": {"rc_fmas": {"trials_ms": [1500], "stages_ms": stages}}},
        "st-sw": {
            "methods": {
                "conventional": {"trials_ms": [3800], "relative_l2": {"weighted_power": 0.0, "weights": 0.0}},
                "one_plane": {
                    "trials_ms": [1100],
                    "stages_ms": stages,
                    "relative_l2": {"weighted_power": 0.4, "weights": 0.37},
                },
            }
        },
        "dmas": {
            "frame_chunk": 128,
            "methods": {
                "conventional": {"trials_ms": [6400], "relative_l2": {"response": 0.0}},
                "hybrid": {"trials_ms": [1100], "stages_ms": stages, "relative_l2": {"response": 0.109}},
            },
        },
    }


def test_rows_cover_every_method_in_a_stable_order(report_module):
    rows = report_module.rows_from_suites(_suites())
    unfiltered = [r.method for r in rows if r.table == "unfiltered"]
    filtered = [r.method for r in rows if r.table == "filtered"]
    assert unfiltered == ["OPW", "Two-stage OPW", "XDoppler", "mach FPM reference"]
    assert filtered[0] == "OPW"
    assert set(filtered) == {
        "OPW",
        "Two-stage OPW 8/λ",
        "Two-stage OPW 16/λ",
        "RC-FMAS",
        "St-SW",
        "St-SW one-plane",
        "DMAS-CCF-ACF",
        "DMAS hybrid",
    }


def test_row_statistics_and_errors(report_module):
    rows = {row.key: row for row in report_module.rows_from_suites(_suites())}
    opw = rows["unfiltered/OPW"]
    assert opw.median_ms == 950 and (min(opw.samples_ms), max(opw.samples_ms)) == (900, 1000)
    assert opw.upload_ms == 10.0 and opw.compute_ms == 940.0
    assert rows["unfiltered/Two-stage OPW"].error == 0.077
    assert (
        rows["filtered/Two-stage OPW 8/λ"].filter_ms == 300
        and "blood IQ 22.6%" in rows["filtered/Two-stage OPW 8/λ"].notes
    )
    hybrid = rows["filtered/DMAS hybrid"]
    assert hybrid.error == 0.109 and hybrid.error_label == "response" and "chunk 128" in hybrid.notes
    assert hybrid.upload_ms == 21 and hybrid.filter_ms == 305
    assert "weights 37.0%" in rows["filtered/St-SW one-plane"].notes
    assert rows["filtered/RC-FMAS"].error is None


def test_skipped_cases_are_reported_not_dropped(report_module):
    skipped = next(r for r in report_module.rows_from_suites(_suites()) if r.method == "Two-stage OPW 16/λ")
    assert skipped.status == "skipped" and "memory" in skipped.reason and skipped.median_ms is None


def test_unrecognised_suites_produce_no_rows(report_module):
    assert report_module.rows_from_suites({"reconstruction": {"bad": 1}, "dmas": {"module": "mock"}, "other": 3}) == []


def _report(report_module, scale=1.0, **env):
    environment = {"gpu": "Test GPU", "git_commit": "abc1234", "git_dirty": False, "max_sm_clock_mhz": 3000.0} | env
    suites = _suites(scale)
    return {
        "schema": report_module.SCHEMA_VERSION,
        "environment": environment,
        "telemetry": {"median_sm_clock_mhz": 2800.0, "max_power_w": 180.0, "max_temperature_c": 60.0},
        "warnings": [],
        "workload": dict(
            grid=80,
            elements=80,
            angles=16,
            frames=200,
            repeat=3,
            rank_start=40,
            rank_stop=200,
            grid_shape="80 x 157 x 80",
        ),
        "targets": {"frames": 200, "prf_hz": 500, "reconstruction_only_ms": 400, "complete_pipeline_ms": 400},
        "rows": [{**vars(row), "key": row.key} for row in report_module.rows_from_suites(suites)],
        "suites": suites,
    }


def _render(report_module, report):
    output = io.StringIO()
    report_module.render(Console(file=output, width=200, color_system=None), report)
    return output.getvalue()


def test_render_shows_environment_budget_and_errors(report_module):
    text = _render(report_module, _report(report_module))
    assert "Test GPU" in text and "commit abc1234" in text
    assert "Unfiltered reconstruction" in text and "Channel-filtered reconstruction" in text
    assert "950 (900-1,000)" in text
    assert "✗ 2.4x" in text  # 950 ms against the 400 ms budget.
    assert "10.9%" in text and "7.7%" in text and "ref" in text
    assert "DMAS hybrid: chunk 128" in text and "St-SW one-plane: weights 37.0%" in text
    assert "weighted power (St-SW)" in text and "response (DMAS)" in text
    assert "skipped: insufficient GPU memory" in text
    assert "{" not in text and "nan" not in text.lower()


def test_render_survives_narrow_terminals(report_module):
    output = io.StringIO()
    report_module.render(Console(file=output, width=80, color_system=None), _report(report_module))
    assert "950 (900-1,000)" in output.getvalue()  # Numbers are never truncated; method names wrap instead.


def test_warnings_flag_throttling_foreign_processes_and_dirty_trees(report_module):
    env = {
        "max_sm_clock_mhz": 3000.0,
        "power_limit_w": 100.0,
        "foreign_gpu_processes": ["python (7390 MiB)"],
        "git_dirty": True,
    }
    notes = report_module.warnings_for(env, {"median_sm_clock_mhz": 2000.0, "max_power_w": 100.0})
    text = " ".join(notes)
    assert ("2000 MHz" in text and "power limit" in text.lower()) or "100 W limit" in text
    assert "Other GPU processes" in text and "uncommitted" in text
    assert report_module.warnings_for({"max_sm_clock_mhz": 3000.0}, {"median_sm_clock_mhz": 2900.0}) == []


def test_telemetry_summary_ignores_idle_samples(report_module):
    suites = {
        "a": {
            "trials": [
                {
                    "telemetry_clock_mhz_power_w_temperature_c_utilization_percent": [
                        [2800, 150, 60, 100],
                        [300, 20, 40, 0],
                        [2700, 190, 65, 98],
                    ]
                }
            ]
        }
    }
    summary = report_module.telemetry_summary(suites)
    assert summary == {"median_sm_clock_mhz": 2750, "max_power_w": 190, "max_temperature_c": 65}
    assert report_module.telemetry_summary({}) == {}


def test_compare_reports_changes_and_mismatches(report_module):
    before = _report(report_module, scale=1.0)
    after = _report(report_module, scale=0.5, gpu="Other GPU")
    output = io.StringIO()
    report_module.compare(Console(file=output, width=200, color_system=None), before, after, labels=("old", "new"))
    text = output.getvalue()
    assert "-50.0%" in text and "different GPUs" in text
    assert "before = old: Test GPU" in text and "after = new: Other GPU" in text
    with pytest.raises(ValueError, match="schema"):
        report_module.compare(Console(file=output), {"schema": 1}, after)


def test_build_report_is_strict_json_and_roundtrips(report_module):
    suites = _suites()
    report = report_module.build_report(suites, {"repeat": 3}, {"frames": 200})
    again = json.loads(json.dumps(report, allow_nan=False))
    assert again["schema"] == report_module.SCHEMA_VERSION
    assert {"environment", "rows", "suites", "warnings"} <= set(again)
    assert all(report_module.row_from_dict(row).key == row["key"] for row in again["rows"])
