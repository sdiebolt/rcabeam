"""Recording, noise, tissue phantom and scoring of the spinning-ball benchmark, without Field II or a GPU."""

import importlib

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    return importlib.import_module("validation.spinning_ball.field_ii"), importlib.import_module(
        "validation.spinning_ball.analysis"
    )


def _recording(field_ii, spinning_ball, tissue=True):
    rng = np.random.default_rng(0)
    ball, sequence = field_ii.Ball(scatterers=10), field_ii.Sequence(angles_deg=(0.0, 4.0), frames=3)
    rc, cr = (rng.normal(size=(16, 4, 2, 3)).astype(np.float32) for _ in range(2))
    extras = (
        field_ii.Tissue(density_per_mm3=1.0),
        10 * rng.normal(size=(16, 4, 2)).astype(np.float32),
        rng.normal(size=(16, 4, 2)).astype(np.float32),
    )
    return spinning_ball.Recording(ball, sequence, rc, cr, 8e-6, *(extras if tissue else ()))


@pytest.mark.parametrize("tissue", [False, True])
def test_recording_round_trips(modules, tmp_path, tissue):
    field_ii, spinning_ball = modules
    recording = _recording(field_ii, spinning_ball, tissue)
    spinning_ball.save(tmp_path / "rf.npz", recording)
    loaded = spinning_ball.load(tmp_path / "rf.npz")
    assert loaded.ball == recording.ball and loaded.sequence == recording.sequence and loaded.tissue == recording.tissue
    np.testing.assert_array_equal(loaded.rc, recording.rc)
    assert (loaded.tissue_rc is None) == (not tissue)
    if tissue:
        np.testing.assert_array_equal(loaded.tissue_cr, recording.tissue_cr)


def test_noise_is_set_by_the_ball_not_the_tissue(modules):
    field_ii, spinning_ball = modules
    recording = _recording(field_ii, spinning_ball, tissue=True)
    rc, cr = spinning_ball.total_rf(recording, snr_db=20.0)
    assert rc.shape == recording.rc.shape and rc.dtype == np.float32
    residual = np.concatenate(
        [
            (rc - recording.rc - recording.tissue_rc[..., None]).ravel(),
            (cr - recording.cr - recording.tissue_cr[..., None]).ravel(),
        ]
    )
    ball_power = np.mean(np.concatenate([recording.rc.ravel(), recording.cr.ravel()]) ** 2)
    assert np.mean(residual**2) == pytest.approx(ball_power / 100, rel=0.1)
    noiseless, _ = spinning_ball.total_rf(recording, snr_db=None)
    np.testing.assert_allclose(noiseless, recording.rc + recording.tissue_rc[..., None])
    assert spinning_ball.tissue_to_blood_db(recording) > 10


def test_tissue_fills_the_box_outside_the_ball_at_the_requested_density(modules):
    field_ii, _ = modules
    ball = field_ii.Ball()
    tissue = field_ii.Tissue(half_extent=(1e-3, 1e-3, 1e-3), density_per_mm3=200.0, amplitude=5.0)
    points, amplitudes = tissue.draw(ball)
    offset = points - np.asarray(ball.center)
    assert np.abs(offset).max() <= 1e-3 + 1e-12 and np.linalg.norm(offset, axis=1).min() > ball.radius - 1e-12
    assert len(points) == pytest.approx(
        200 * 8 * (1 - np.pi / 6), rel=0.1
    )  # The box is 2 mm wide; the ball fills pi/6 of it.
    assert amplitudes.std() == pytest.approx(5.0, rel=0.15)


@pytest.mark.parametrize("moving", [False, True])
def test_tissue_jobs_cover_every_scatterer_once_per_aperture_angle_and_state(modules, moving):
    field_ii, _ = modules
    ball, sequence = field_ii.Ball(), field_ii.Sequence(angles_deg=(-4.0, 4.0), frames=3)
    tissue = field_ii.Tissue(
        half_extent=(1e-3, 1e-3, 1e-3),
        density_per_mm3=500.0,
        chunk=300,
        motion_amplitude=20e-6 if moving else 0.0,
        states=5,
    )
    jobs = field_ii._tissue_jobs(tissue, ball, sequence)
    states = 5 if moving else 1
    assert set(jobs["state"]) == set(range(states))
    np.testing.assert_allclose(sorted(set(jobs["shifts"])), tissue.state_shifts())
    if moving:
        assert 0.0 in tissue.state_shifts() and tissue.state_shifts()[-1] == pytest.approx(20e-6)
    count = len(jobs["points"])
    for config in (1, 2):
        for angle in (1, 2):
            for state in range(states):
                selected = (jobs["config"] == config) & (jobs["angle"] == angle) & (jobs["state"] == state)
                covered = np.concatenate(
                    [
                        np.arange(start, stop + 1)
                        for start, stop in zip(jobs["first"][selected], jobs["last"][selected], strict=True)
                    ]
                )
                np.testing.assert_array_equal(np.sort(covered), np.arange(1, count + 1))


def test_displacement_interpolation_reproduces_cubics_and_stays_inside_the_grid(modules):
    field_ii, _ = modules
    positions = np.linspace(-20e-6, 20e-6, 11)
    values = (positions * 1e5) ** 3 - 2 * (positions * 1e5) + 1  # A cubic; four-point Lagrange is exact for it.
    for target in (-20e-6, -13.7e-6, 0.0, 6.1e-6, 20e-6, 25e-6):
        indices, weights = field_ii.interpolation_weights(positions, target)
        clipped = np.clip(target, -20e-6, 20e-6)
        assert weights.sum() == pytest.approx(1.0)
        assert weights @ values[indices] == pytest.approx((clipped * 1e5) ** 3 - 2 * clipped * 1e5 + 1, abs=1e-9)
    assert field_ii.interpolation_weights([0.0], 3.0)[1].tolist() == [1.0]


def test_pulsation_is_a_sinusoid_that_starts_at_zero(modules):
    field_ii, _ = modules
    tissue = field_ii.Tissue(motion_amplitude=20e-6, motion_hz=5.0)
    assert tissue.displacement(0.0) == 0.0
    assert tissue.displacement(0.05) == pytest.approx(20e-6)  # A quarter period at 5 Hz.
    assert np.abs(tissue.displacement(np.linspace(0, 0.4, 200))).max() <= 20e-6 + 1e-12


def test_moving_tissue_adds_its_own_frames_to_the_ball(modules):
    field_ii, spinning_ball = modules
    rng = np.random.default_rng(2)
    recording = _recording(field_ii, spinning_ball, tissue=True)
    moving = spinning_ball.Recording(
        recording.ball,
        recording.sequence,
        recording.rc,
        recording.cr,
        recording.t_start,
        field_ii.Tissue(motion_amplitude=20e-6),
        rng.normal(size=(16, 4, 2, 3)).astype(np.float32),
        rng.normal(size=(16, 4, 2, 3)).astype(np.float32),
    )
    rc, _ = spinning_ball.total_rf(moving, snr_db=None)
    np.testing.assert_allclose(rc, moving.rc + moving.tissue_rc)
    assert moving.tissue.moving and not field_ii.Tissue().moving


def _core_ball_map(spinning_ball, ball, grid, inside, outside):
    _, _, _, radius = spinning_ball._regions(ball, grid)
    return np.where(radius <= ball.radius, inside, outside)


def test_a_perfect_map_scores_perfectly_and_the_degree_rescales_the_contrast(modules):
    field_ii, spinning_ball = modules
    ball = field_ii.Ball()
    grid = spinning_ball.volume_grid(ball, step=0.1e-3)
    values = _core_ball_map(spinning_ball, ball, grid, 1.0, 0.01)
    power = spinning_ball.score_map(values, ball, grid, degree=2.0)
    amplitude = spinning_ball.score_map(values, ball, grid, degree=1.0)
    assert power["dice"] == pytest.approx(1.0) and power["cv"] == pytest.approx(0.0) and power["center_mm"] < 1e-3
    assert power["contrast_db"] == pytest.approx(
        20.0
    )  # A core 100x the background is an amplitude ratio of 10 for d = 2.
    assert amplitude["contrast_db"] == pytest.approx(40.0)


def test_relative_difference_ignores_scale_and_sees_shape(modules):
    field_ii, spinning_ball = modules
    ball = field_ii.Ball()
    grid = spinning_ball.volume_grid(ball, step=0.1e-3)
    rng = np.random.default_rng(1)
    a = rng.random(tuple(len(v) for v in grid)) + 0.5
    assert spinning_ball.relative_difference(a, 3.0 * a, ball, grid) == pytest.approx(0.0, abs=1e-9)
    assert spinning_ball.relative_difference(a, rng.random(a.shape) + 0.5, ball, grid) > 0.05


def test_tissue_motion_is_described_in_the_output(modules):
    field_ii, spinning_ball = modules
    assert spinning_ball._motion(field_ii.Tissue()) == "static"
    assert spinning_ball._motion(field_ii.Tissue(motion_amplitude=20e-6, motion_hz=5.0)) == "pulsating 20 um at 5 Hz"


def _fake_run(offset):
    velocity = {"ideal-15": {"bias_mm_s": offset, "rmse_mm_s": 1.0 + offset, "correlation": 0.99, "slope": 0.9}}
    scores = {
        "opw": {
            "ideal-15": {"contrast_db": 30.0 + offset, "dice": 0.9, "cv": 0.1, "center_mm": 0.01, "difference": 0.0},
            "bs100bw": {"contrast_db": 29.0 + offset, "dice": 0.9, "cv": 0.1, "center_mm": 0.01, "difference": 0.05},
        }
    }
    return velocity, scores


def test_aggregate_reports_the_mean_and_sample_std_over_recordings(modules):
    _, spinning_ball = modules
    count, velocity, scores = spinning_ball.aggregate([_fake_run(0.0), _fake_run(1.0), _fake_run(2.0)])
    assert count == 3
    assert velocity["ideal-15"]["rmse_mm_s"] == pytest.approx((2.0, 1.0))
    assert velocity["ideal-15"]["correlation"] == pytest.approx((0.99, 0.0))
    assert scores["opw"]["bs100bw"]["contrast_db"] == pytest.approx((30.0, 1.0))
    single = spinning_ball.aggregate([_fake_run(0.5)])
    assert single[2]["opw"]["ideal-15"]["dice"] == (0.9, 0.0)


def test_aggregate_renders_one_row_per_method_and_mode(modules):
    import io

    from rich.console import Console

    field_ii, spinning_ball = modules
    output = io.StringIO()
    aggregated = spinning_ball.aggregate([_fake_run(0.0), _fake_run(1.0)])
    spinning_ball.render_aggregate(
        Console(file=output, width=140, color_system=None),
        _recording(field_ii, spinning_ball, False),
        20.0,
        0,
        aggregated,
    )
    text = output.getvalue()
    assert "2 recordings" in text and "±" in text and "OPW" in text and "bs100bw" in text


@pytest.mark.cuda_extension
def test_dmas_subvolumes_are_the_compressed_channel_sums_with_nonnegative_weights(modules):
    from rcabeam import RCAGeometry, delay_rca_channel_data, signed_sqrt

    _, spinning_ball = modules
    rng = np.random.default_rng(4)
    el = np.linspace(-1.2e-3, 1.2e-3, 7)
    geom = RCAGeometry(x_el=el, y_el=el, fs=20e6, f_demod=15e6, fnumber=1)
    angles = np.array([-0.1, 0.0, 0.08])
    grid = (np.linspace(-0.6e-3, 0.6e-3, 3), np.linspace(4.5e-3, 6.0e-3, 5), np.linspace(-0.6e-3, 0.6e-3, 3))
    shape = (48, el.size, angles.size, 2)
    iq_rc, iq_cr = ((rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64) for _ in range(2))
    rc, cr, weights = spinning_ball.dmas_subvolumes(iq_rc, iq_cr, 4.9e-6, angles, grid, geom)
    assert rc.shape == cr.shape == weights.shape == (3, 5, 3, 2)
    channels, _, _ = delay_rca_channel_data(iq_rc[..., 1], angles, 4.9e-6, grid, geom, "RC")
    np.testing.assert_allclose(rc[..., 1], signed_sqrt(channels).sum(axis=-1), rtol=1e-4, atol=1e-4)
    assert np.isfinite(weights).all() and (weights >= 0).all()
