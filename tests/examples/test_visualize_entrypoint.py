"""The viewer entry point routes lazily and rejects invalid configurations."""

import importlib
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("headless", [False, True])
def test_visualize_runs_all_methods_without_selection(monkeypatch, headless):
    entry = importlib.import_module("examples.visualize")
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return "volumes", "grid"

    monkeypatch.setitem(sys.modules, "examples.viewer.rca_visualization", SimpleNamespace(main=run))
    assert entry.main(["--headless"] if headless else []) == ("volumes", "grid")
    assert calls == [{"show": not headless, "scene": "targets", "view": "all", "save": None}]


@pytest.mark.parametrize("args", [["rca"], ["two-stage"], ["interpolation"], ["--fast"]])
def test_visualize_rejects_selection_arguments(args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("examples.visualize").main(args)


def test_help_does_not_import_the_viewer(monkeypatch, capsys):
    entry = importlib.import_module("examples.visualize")

    def reject_import(name):
        raise AssertionError(f"Top-level help must not import optional suite {name}")

    monkeypatch.setitem(sys.modules, "examples.viewer.rca_visualization", SimpleNamespace(main=reject_import))
    with pytest.raises(SystemExit, match="0"):
        entry.main(["--help"])
    assert "napari" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        entry.main(["missing"])


@pytest.mark.parametrize(
    "args", [["--grid", "0"], ["--frequency", "nan"], ["--matrix", "--matrix-side", "0"], ["--angles", "1"]]
)
def test_visualization_invalid_configuration(args):
    with pytest.raises(SystemExit, match="2"):
        importlib.import_module("examples.visualize").main(args)
