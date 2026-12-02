"""The spinning-ball command line routes each subcommand to the right modules; Field II and the GPU are stubbed."""

import importlib

import numpy as np
import pytest


@pytest.fixture
def modules():
    return (
        importlib.import_module("validation.spinning_ball.__main__"),
        importlib.import_module("validation.spinning_ball.field_ii"),
        importlib.import_module("validation.spinning_ball.analysis"),
    )


def _recording(field_ii, analysis, tissue=False):
    rng = np.random.default_rng(0)
    ball, sequence = field_ii.Ball(scatterers=10), field_ii.Sequence(angles_deg=(0.0, 4.0), frames=3)
    rc, cr = (rng.normal(size=(16, 4, 2, 3)).astype(np.float32) for _ in range(2))
    extra = (field_ii.Tissue(), rc[..., 0], cr[..., 0]) if tissue else ()
    return analysis.Recording(ball, sequence, rc, cr, 8e-6, *extra)


def test_simulate_runs_field_ii_then_saves_the_recording(modules, monkeypatch, tmp_path):
    cli, field_ii, analysis = modules
    calls = {}
    rc = np.zeros((16, 4, 3, 5), np.float32)
    monkeypatch.setattr(
        field_ii, "simulate", lambda ball, sequence, work_dir, **kw: calls.update(sim=(ball, sequence, kw))
    )
    monkeypatch.setattr(field_ii, "assemble", lambda ball, sequence, work_dir: (rc, rc, 8e-6, 1.0))
    cli.main(
        [
            "simulate",
            "--work-dir",
            str(tmp_path),
            "--workers",
            "3",
            "--angles",
            "3",
            "--frames",
            "5",
            "--scatterers",
            "20",
        ]
    )
    ball, sequence, kwargs = calls["sim"]
    assert ball.scatterers == 20 and sequence.frames == 5 and len(sequence.angles_deg) == 3 and kwargs["workers"] == 3
    loaded = analysis.load(tmp_path / "rf.npz")
    assert loaded.sequence == sequence and loaded.tissue is None


def test_add_tissue_keeps_the_ball_and_adds_the_tissue(modules, monkeypatch, tmp_path):
    cli, field_ii, analysis = modules
    recording = _recording(field_ii, analysis)
    analysis.save(tmp_path / "rf.npz", recording)
    monkeypatch.setattr(field_ii, "simulate_tissue", lambda *a, **kw: None)
    monkeypatch.setattr(field_ii, "assemble", lambda *a, **kw: (None, None, None, 2.0))
    scales = []
    monkeypatch.setattr(
        field_ii,
        "assemble_tissue",
        lambda tissue, ball, sequence, work_dir, scale, name: (
            scales.append(scale) or (recording.rc[..., 0], recording.cr[..., 0])
        ),
    )
    cli.main(
        [
            "add-tissue",
            "--work-dir",
            str(tmp_path),
            "--density",
            "10",
            "--motion-um",
            "0",
            "--output",
            str(tmp_path / "out.npz"),
        ]
    )
    loaded = analysis.load(tmp_path / "out.npz")
    assert scales == [2.0] and loaded.tissue is not None and loaded.tissue.density_per_mm3 == 10.0
    np.testing.assert_array_equal(loaded.rc, recording.rc)


def test_score_runs_one_clutter_rank_or_a_sweep(modules, monkeypatch, tmp_path):
    cli, field_ii, analysis = modules
    analysis.save(tmp_path / "rf.npz", _recording(field_ii, analysis, tissue=True))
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
    "args", [["simulate", "--frames", "0"], ["simulate", "--angles", "0"], ["add-tissue", "--density", "0"]]
)
def test_invalid_numbers_are_rejected(modules, args):
    with pytest.raises(SystemExit, match="2"):
        modules[0].main(args)


def test_score_averages_several_recordings_and_rejects_a_sweep_across_them(modules, monkeypatch, tmp_path):
    cli, field_ii, analysis = modules
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        analysis.save(tmp_path / name / "rf.npz", _recording(field_ii, analysis, tissue=True))
    seen = {"runs": 0}
    monkeypatch.setattr(analysis, "run", lambda recording, **kw: seen.update(runs=seen["runs"] + 1) or ((), {}, {}))
    monkeypatch.setattr(analysis, "aggregate", lambda runs: seen.update(aggregated=len(runs)) or "stats")
    monkeypatch.setattr(
        analysis, "render_aggregate", lambda console, recording, snr, rank, stats: seen.update(shown=stats)
    )
    cli.main(["score", "--work-dir", str(tmp_path / "a"), str(tmp_path / "b"), "--clutter-rank", "4"])
    assert seen["runs"] == 2 and seen["aggregated"] == 2 and seen["shown"] == "stats"
    with pytest.raises(SystemExit, match="2"):
        cli.main(["score", "--work-dir", str(tmp_path / "a"), str(tmp_path / "b"), "--clutter-rank", "1", "4"])


def test_seeds_reach_the_ball_and_the_tissue(modules, monkeypatch, tmp_path):
    cli, field_ii, _ = modules
    calls = {}
    rc = np.zeros((16, 4, 3, 5), np.float32)
    monkeypatch.setattr(field_ii, "simulate", lambda ball, sequence, work_dir, **kw: calls.update(ball=ball))
    monkeypatch.setattr(field_ii, "assemble", lambda *a, **kw: (rc, rc, 8e-6, 1.0))
    cli.main(["simulate", "--work-dir", str(tmp_path), "--seed", "42", "--frames", "5", "--angles", "3"])
    assert calls["ball"].seed == 42
    monkeypatch.setattr(field_ii, "simulate_tissue", lambda tissue, *a, **kw: calls.update(tissue=tissue))
    monkeypatch.setattr(field_ii, "assemble_tissue", lambda *a, **kw: (rc[..., 0], rc[..., 0]))
    cli.main(["add-tissue", "--work-dir", str(tmp_path), "--seed", "99"])
    assert calls["tissue"].seed == 99


def test_velocity_compares_the_estimators_on_the_chosen_recording(modules, monkeypatch, tmp_path):
    cli, field_ii, analysis = modules
    analysis.save(tmp_path / "rf.npz", _recording(field_ii, analysis, tissue=True))
    seen = {}
    monkeypatch.setattr(
        analysis, "velocity_estimators", lambda recording, **kw: seen.update(kw, tissue=recording.tissue) or ({}, 0.0)
    )
    monkeypatch.setattr(analysis, "render_estimators", lambda *a, **kw: seen.update(shown=True))
    cli.main(
        [
            "velocity",
            "--work-dir",
            str(tmp_path),
            "--clutter-rank",
            "4",
            "--window",
            "5",
            "--snr-db",
            "0",
            "--no-tissue",
        ]
    )
    assert seen["clutter_rank"] == 4 and seen["window"] == 5 and seen["snr_db"] is None
    assert seen["tissue"] is None and seen["shown"]
    with pytest.raises(SystemExit, match="2"):
        cli.main(["velocity", "--work-dir", str(tmp_path), "--window", "0"])
