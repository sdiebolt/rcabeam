"""The timing benchmark validates its arguments before importing any suite."""

import importlib
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("args", [["two-stage"], ["--method", "opw"], ["--no-matrix"]])
def test_benchmark_rejects_selection_arguments(args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("benchmarks.timing").main(args)


def test_help_and_unknown_arguments_do_not_import_the_suites(monkeypatch, capsys):
    entry = importlib.import_module("benchmarks.timing")

    def reject_import(name):
        raise AssertionError(f"Top-level help must not import optional suite {name}")

    monkeypatch.setitem(sys.modules, "benchmarks.opw_pipeline", SimpleNamespace(main=reject_import))
    with pytest.raises(SystemExit, match="0"):
        entry.main(["--help"])
    assert "SVD channel" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        entry.main(["missing"])
