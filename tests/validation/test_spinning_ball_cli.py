"""The spinning-ball command line routes each subcommand to the right modules; Field II and the GPU are stubbed."""

import dataclasses

import numpy as np
import pytest

from validation.spinning_ball import __main__ as cli
from validation.spinning_ball import analysis, field_ii


def test_simulate_runs_field_ii_then_saves_the_recording(monkeypatch, tmp_path):
    calls = {}
    rc = np.zeros((16, 4, 3, 5), np.float32)
    monkeypatch.setattr(
        field_ii, "simulate", lambda ball, sequence, work_dir, **kw: calls.update(sim=(ball, sequence, kw))
    )
    monkeypatch.setattr(field_ii, "assemble", lambda ball, sequence, work_dir: (rc, rc, 8e-6, 3.0))
    argv = ["simulate", "--work-dir", str(tmp_path), "--workers", "3", "--angles", "3", "--frames", "5"]
    cli.main([*argv, "--scatterers", "20", "--seed", "42"])
    ball, sequence, kwargs = calls["sim"]
    assert ball.scatterers == 20 and ball.seed == 42 and kwargs["workers"] == 3
    assert sequence.frames == 5 and len(sequence.angles_deg) == 3
    loaded = analysis.load(tmp_path / "rf.npz")
    assert loaded.sequence == sequence and loaded.tissue is None and loaded.scale == 3.0


@pytest.mark.parametrize("stored_scale", [None, 2.0])
def test_add_tissue_keeps_the_ball_and_reuses_its_scale(make_recording, monkeypatch, tmp_path, stored_scale):
    recording = dataclasses.replace(make_recording(), scale=stored_scale)
    analysis.save(tmp_path / "rf.npz", recording)
    calls = {}
    monkeypatch.setattr(field_ii, "simulate_tissue", lambda tissue, *a, **kw: calls.update(tissue=tissue))
    # Only recordings saved without their scale reassemble the ball.
    monkeypatch.setattr(field_ii, "assemble", lambda *a, **kw: (None, None, None, 2.0))
    monkeypatch.setattr(
        field_ii,
        "assemble_tissue",
        lambda tissue, ball, sequence, work_dir, scale, name: (
            calls.update(scale=scale) or (recording.rc[..., 0], recording.cr[..., 0])
        ),
    )
    output = tmp_path / "out.npz"
    cli.main(["add-tissue", "--work-dir", str(tmp_path), "--density", "10", "--seed", "99", "--output", str(output)])
    loaded = analysis.load(output)
    assert calls["scale"] == 2.0 and calls["tissue"].seed == 99 and loaded.scale == 2.0
    assert loaded.tissue is not None and loaded.tissue.density_per_mm3 == 10.0
    np.testing.assert_array_equal(loaded.rc, recording.rc)


def test_score_runs_one_clutter_rank_or_a_sweep(make_recording, monkeypatch, tmp_path):
    analysis.save(tmp_path / "rf.npz", make_recording(tissue=True))
    seen = {}
    monkeypatch.setattr(analysis, "run", lambda recording, **kw: seen.update(run=kw) or ((), {}, {}))
    monkeypatch.setattr(analysis, "render", lambda *a, **kw: seen.update(render=True))
    cli.main(["score", "--work-dir", str(tmp_path)])
    assert seen["run"]["clutter_rank"] == 2 and seen["render"]  # Two components with tissue, by default.
    monkeypatch.setattr(
        analysis, "sweep", lambda recording, ranks, **kw: seen.update(sweep=list(ranks)) or ({}, {}, {})
    )
    monkeypatch.setattr(analysis, "render_sweep", lambda *a, **kw: seen.update(swept=True))
    cli.main(["score", "--work-dir", str(tmp_path), "--clutter-rank", "1", "4"])
    assert seen["sweep"] == [1, 4] and seen["swept"]


@pytest.mark.parametrize(
    "args",
    [
        ["simulate", "--frames", "0"],
        ["simulate", "--angles", "0"],
        ["add-tissue", "--density", "0"],
        ["add-tissue", "--states", "0"],
        ["add-tissue", "--motion-um", "20", "--states", "3"],
    ],
)
def test_invalid_numbers_are_rejected(args):
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)


def test_tissue_box_must_exceed_the_ball(make_recording, tmp_path):
    analysis.save(tmp_path / "rf.npz", make_recording())
    with pytest.raises(SystemExit, match="2"):
        cli.main(["add-tissue", "--work-dir", str(tmp_path), "--half-extent-mm", "1"])


def test_score_averages_several_recordings_and_rejects_a_sweep_across_them(make_recording, monkeypatch, tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        analysis.save(tmp_path / name / "rf.npz", make_recording(tissue=True))
    seen = {"runs": 0}
    monkeypatch.setattr(analysis, "run", lambda recording, **kw: seen.update(runs=seen["runs"] + 1) or ((), {}, {}))
    monkeypatch.setattr(analysis, "aggregate", lambda runs: seen.update(aggregated=len(runs)) or "stats")
    monkeypatch.setattr(
        analysis, "render_aggregate", lambda console, recording, snr, rank, stats: seen.update(shown=stats)
    )
    dirs = ["--work-dir", str(tmp_path / "a"), str(tmp_path / "b")]
    cli.main(["score", *dirs, "--clutter-rank", "4"])
    assert seen["runs"] == 2 and seen["aggregated"] == 2 and seen["shown"] == "stats"
    for extra in (["--clutter-rank", "1", "4"], ["--output", str(tmp_path / "maps.npz")]):
        with pytest.raises(SystemExit, match="2"):
            cli.main(["score", *dirs, *extra])


def test_velocity_compares_the_estimators_on_the_chosen_recording(make_recording, monkeypatch, tmp_path):
    analysis.save(tmp_path / "rf.npz", make_recording(tissue=True))
    seen = {}
    monkeypatch.setattr(
        analysis, "velocity_estimators", lambda recording, **kw: seen.update(kw, tissue=recording.tissue) or ({}, 0.0)
    )
    monkeypatch.setattr(analysis, "render_estimators", lambda *a, **kw: seen.update(shown=True))
    argv = ["velocity", "--work-dir", str(tmp_path), "--clutter-rank", "4", "--window", "5", "--snr-db", "0"]
    cli.main([*argv, "--no-tissue"])
    assert seen["clutter_rank"] == 4 and seen["window"] == 5 and seen["snr_db"] is None
    assert seen["tissue"] is None and seen["shown"]
    with pytest.raises(SystemExit, match="2"):
        cli.main(["velocity", "--work-dir", str(tmp_path), "--window", "0"])
