"""The viewer entry point imports the viewer only when it runs."""

import sys
from types import SimpleNamespace

import pytest

from examples import visualize


@pytest.mark.parametrize("headless", [False, True])
def test_visualize_runs_all_methods_without_selection(monkeypatch, headless):
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return "volumes", "grid"

    monkeypatch.setitem(sys.modules, "examples.viewer.rca_visualization", SimpleNamespace(main=run))
    assert visualize.main(["--headless"] if headless else []) == ("volumes", "grid")
    assert calls == [{"show": not headless, "scene": "targets", "view": "all", "save": None}]


def test_help_does_not_import_the_viewer(monkeypatch, capsys):
    def reject_import(name):
        raise AssertionError(f"Top-level help must not import optional suite {name}")

    monkeypatch.setitem(sys.modules, "examples.viewer.rca_visualization", SimpleNamespace(main=reject_import))
    with pytest.raises(SystemExit, match="0"):
        visualize.main(["--help"])
    assert "napari" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        visualize.main(["missing"])
