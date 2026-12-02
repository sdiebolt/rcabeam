"""Beamform simulated spinning-ball RF with rcabeam and compare the Doppler velocity with the analytic field.

The RF comes from Field II (see ``field_ii.py``). Each acquisition mode converts the same RF to IQ the way the
Vantage would: ``bs100bw`` is direct quadrature sampling at 15 MS/s, whose Q sample is taken a quarter carrier period
after I, and ``ideal-15`` and ``ideal-30`` demodulate by mixing and lowpass filtering at 15 and 30 MS/s.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np
from rich.table import Table

from rcabeam import (
    RCAGeometry,
    beamform_apertures,
    beamform_ensemble,
    delay_rca_channel_data,
    dmas_ccf_acf_core,
    ensemble_pd_from_channels,
    kasai_velocity,
    nyquist_velocity,
    signed_sqrt,
    xdoppler_velocity,
)
from support import probe
from validation.spinning_ball.field_ii import SOUND_SPEED, Ball, Sequence, Tissue, iq_from_rf, kasai_axial_velocity

MODES = ("ideal-15", "bs100bw")  # ``ideal-30`` is also available; it keeps twice the noise bandwidth.
METHODS = {
    "opw": "OPW",
    "xdoppler": "XDoppler",
    "rc_fmas": "RC-FMAS",
    "st_sw": "St-SW",
    "dmas": "DMAS-CCF-ACF",
    "dmas_hybrid": "DMAS hybrid",
}
REFERENCE_MODE = "ideal-15"
EVALUATION_RADIUS = 0.7  # Fraction of the ball radius scored; the point-spread function blurs the edge.


@dataclass(frozen=True)
class Recording:
    """Simulated RF: the moving ball (samples, channels, angles, frames) and optional tissue.

    Static tissue is (samples, channels, angles), the same in every frame; moving tissue has a trailing frame axis.
    """

    ball: Ball
    sequence: Sequence
    rc: np.ndarray
    cr: np.ndarray
    t_start: float
    tissue: Tissue | None = None
    tissue_rc: np.ndarray | None = None
    tissue_cr: np.ndarray | None = None


def _plain(value):
    return {k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}


def save(path, recording: Recording):
    """Write the RF and the parameters that generated it."""
    meta = dict(ball=asdict(recording.ball), sequence=asdict(recording.sequence))
    arrays = {}
    if recording.tissue is not None:
        meta["tissue"] = asdict(recording.tissue)
        arrays = dict(tissue_rc=recording.tissue_rc, tissue_cr=recording.tissue_cr)
    np.savez(path, rc=recording.rc, cr=recording.cr, t_start=recording.t_start, meta=json.dumps(meta), **arrays)


def load(path) -> Recording:
    """Read ``save`` output."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        tissue = Tissue(**_plain(meta["tissue"])) if "tissue" in meta else None
        return Recording(
            Ball(**_plain(meta["ball"])),
            Sequence(**_plain(meta["sequence"])),
            data["rc"],
            data["cr"],
            float(data["t_start"]),
            tissue,
            data["tissue_rc"] if tissue else None,
            data["tissue_cr"] if tissue else None,
        )


def total_rf(recording: Recording, snr_db, seed=0):
    """Ball, tissue and white RF noise summed; the noise sits ``snr_db`` below the mean power of the ball's own RF.

    The same noise is used by every acquisition mode. Returns ``(rc, cr)``.
    """
    rc, cr = recording.rc, recording.cr
    if recording.tissue is not None:
        rc, cr = (
            v + (t[..., None] if t.ndim == 3 else t) for v, t in ((rc, recording.tissue_rc), (cr, recording.tissue_cr))
        )
    if snr_db is None:
        return rc, cr
    power = float(np.mean(np.concatenate([recording.rc.ravel(), recording.cr.ravel()]) ** 2))
    sigma = np.sqrt(power / 10 ** (snr_db / 10))
    rng = np.random.default_rng(seed)
    return tuple((v + sigma * rng.standard_normal(v.shape)).astype(np.float32) for v in (rc, cr))


def tissue_to_blood_db(recording: Recording):
    """Mean RF power of the tissue relative to the ball's, in dB."""
    if recording.tissue is None:
        return None
    tissue = np.mean(np.concatenate([recording.tissue_rc.ravel(), recording.tissue_cr.ravel()]) ** 2)
    ball = np.mean(np.concatenate([recording.rc.ravel(), recording.cr.ravel()]) ** 2)
    return float(10 * np.log10(tissue / ball))


def volume_grid(ball: Ball, step=0.05e-3, half_extent=2.2):
    """Imaging grid ``(x, z, y)`` around the ball, ``half_extent`` radii to each side."""
    half = half_extent * ball.radius
    count = round(2 * half / step) + 1
    axis = lambda c: c + np.linspace(-half, half, count)  # noqa: E731
    return axis(ball.center[0]), axis(ball.center[2]), axis(ball.center[1])


def _geometry(rate, fnumber=1.0):
    pos = (np.arange(probe.ELEMENTS) - (probe.ELEMENTS - 1) / 2) * probe.PITCH_M
    return RCAGeometry(x_el=pos, y_el=pos, fs=rate, f_demod=probe.CENTER_HZ, fnumber=fnumber, c=SOUND_SPEED)


def clutter_filter(iq_rc, iq_cr, rank_start, *, joint=True):
    """Remove the first ``rank_start`` temporal singular components of the channel IQ.

    Both apertures share one basis when ``joint`` is true; otherwise each is filtered on its own, as in the XDoppler
    velocity paper, which allows them to have different numbers of frames.
    """
    import cupy as cp

    from rcabeam.gpu_clutter import svd_clutter_filter

    groups = [(iq_rc, iq_cr)] if joint else [(iq_rc,), (iq_cr,)]
    filtered = tuple(
        v
        for group in groups
        for v in svd_clutter_filter(
            tuple(cp.asarray(g) for g in group), rank_start=rank_start, method="svd", precision="complex64"
        )
    )
    result = tuple(np.ascontiguousarray(cp.asnumpy(v)) for v in filtered)
    del filtered
    cp.get_default_memory_pool().free_all_blocks()  # The native beamformer allocates outside CuPy's pool.
    return result


def acquire_staggered(rc, cr, t_start, mode, clutter_rank=0):
    """IQ of the paper's sequence: RC from the even frames and CR from the odd ones, each filtered on its own.

    The recording fires both apertures at every frame, so taking alternate frames gives RC at ``i T`` and CR half a
    volume period later, with ``T`` twice the frame period.
    """
    iq_rc, rate = iq_from_rf(rc[..., 0::2], t_start, mode)
    iq_cr, _ = iq_from_rf(cr[..., 1::2], t_start, mode)
    if clutter_rank:
        iq_rc, iq_cr = clutter_filter(iq_rc, iq_cr, clutter_rank, joint=False)
    return np.ascontiguousarray(iq_rc), np.ascontiguousarray(iq_cr), rate


def acquire(rc, cr, t_start, mode, clutter_rank=0):
    """IQ of both apertures for one acquisition mode (optionally clutter filtered), contiguous, with its rate."""
    iq_rc, rate = iq_from_rf(rc, t_start, mode)
    iq_cr, _ = iq_from_rf(cr, t_start, mode)
    if clutter_rank:
        iq_rc, iq_cr = clutter_filter(iq_rc, iq_cr, clutter_rank)
    return np.ascontiguousarray(iq_rc), np.ascontiguousarray(iq_cr), rate


def reconstruct(rc, cr, t_start, sequence: Sequence, mode, grid, *, fnumber=1.0):
    """Beamformed OPW IQ ``(x, z, y, frames)`` of one acquisition mode."""
    iq_rc, iq_cr, rate = acquire(rc, cr, t_start, mode)
    return beamform_ensemble(
        iq_rc, iq_cr, sequence.angles, sequence.arrival_start(t_start), grid, _geometry(rate, fnumber)
    )


def power_maps(rc, cr, t_start, sequence: Sequence, mode, grid, *, methods=tuple(METHODS), fnumber=1.0, clutter_rank=0):
    """Frame-reduced map of every method for one acquisition mode, plus the OPW IQ for velocity estimation.

    XDoppler and St-SW return power, RC-FMAS the magnitude of its frame-mean cross-product, and DMAS a signed
    response, so the scales differ between methods; compare them through the normalized scores below.
    """
    iq_rc, iq_cr, rate = acquire(rc, cr, t_start, mode, clutter_rank)
    geom, start, angles = _geometry(rate, fnumber), sequence.arrival_start(t_start), sequence.angles
    maps = {}
    iq = beamform_ensemble(iq_rc, iq_cr, angles, start, grid, geom)
    for method in methods:
        if method == "opw":
            maps[method] = np.mean(np.abs(iq) ** 2, axis=-1)
        else:
            maps[method] = ensemble_pd_from_channels(iq_rc, iq_cr, angles, start, grid, geom, method=method)
    return maps, iq


def _regions(ball: Ball, grid):
    x, z, y = grid
    gx, gz, gy = np.meshgrid(x, z, y, indexing="ij")
    radius = np.sqrt((gx - ball.center[0]) ** 2 + (gy - ball.center[1]) ** 2 + (gz - ball.center[2]) ** 2)
    return gx, gy, gz, radius


def score_velocity(iq, ball: Ball, sequence: Sequence, grid):
    """Axial-velocity errors of an IQ ensemble inside the evaluated part of the ball."""
    gx, gy, _gz, radius = _regions(ball, grid)
    inside = radius <= EVALUATION_RADIUS * ball.radius
    truth = ball.axial_velocity(gx, gy)
    velocity = kasai_axial_velocity(iq, sequence.prf_hz)
    error = (velocity - truth)[inside]
    return dict(
        bias_mm_s=float(error.mean() * 1e3),
        rmse_mm_s=float(np.sqrt(np.mean(error**2)) * 1e3),
        correlation=float(np.corrcoef(truth[inside], velocity[inside])[0, 1]),
        slope=float(np.polyfit(truth[inside], velocity[inside], 1)[0]),
        velocity=velocity,
    )


def homogeneity_degree(rc, cr, t_start, sequence: Sequence, ball: Ball, grid, methods):
    """How each method's map scales with the echo amplitude: the degree d in ``map(k * RF) = k**d * map(RF)``.

    OPW and XDoppler are quadratic in amplitude, the signed-square-root methods are linear, so dB contrasts and
    "within 6 dB" thresholds are only comparable once each map is brought to an amplitude scale (``map ** (1 / d)``).
    Measured on noise-free RF, doubling it.
    """
    _, _, _, radius = _regions(ball, grid)
    core = radius <= EVALUATION_RADIUS * ball.radius
    single, double = (
        power_maps(rc * np.float32(k), cr * np.float32(k), t_start, sequence, REFERENCE_MODE, grid, methods=methods)[0]
        for k in (1.0, 2.0)
    )
    return {m: float(np.log2(np.abs(double[m][core]).mean() / np.abs(single[m][core]).mean())) for m in methods}


def score_map(values, ball: Ball, grid, degree=2.0):
    """Scale-free scores of one frame-reduced map against the true ball, on an amplitude scale (``values ** (1 / degree)``).

    ``contrast_db`` compares the core with the background beyond 1.6 radii in amplitude dB; ``cv`` is the speckle
    variation of the amplitude inside the core; ``dice`` overlaps the true ball with the voxels within 6 dB of the
    core median; ``center_mm`` is the distance between the centroids of that segmentation and of the ball.
    """
    gx, gy, gz, radius = _regions(ball, grid)
    amplitude = np.maximum(values.astype(np.float64), 0.0) ** (1.0 / degree)
    core = radius <= EVALUATION_RADIUS * ball.radius
    background = radius > 1.6 * ball.radius
    segmented = amplitude >= 0.5 * np.median(amplitude[core])
    truth = radius <= ball.radius
    centroid = np.array([gx[segmented].mean(), gy[segmented].mean(), gz[segmented].mean()]) if segmented.any() else None
    return dict(
        contrast_db=float(20 * np.log10(amplitude[core].mean() / max(amplitude[background].mean(), 1e-30))),
        cv=float(amplitude[core].std() / amplitude[core].mean()),
        dice=float(2 * np.sum(segmented & truth) / (segmented.sum() + truth.sum())),
        center_mm=float(np.linalg.norm(centroid - np.asarray(ball.center)) * 1e3) if centroid is not None else None,
        degree=degree,
        values=values,
    )


def relative_difference(a, b, ball: Ball, grid):
    """Relative L2 difference of two maps inside the core, after scaling each to unit norm there."""
    _, _, _, radius = _regions(ball, grid)
    core = radius <= EVALUATION_RADIUS * ball.radius
    a, b = np.maximum(a[core], 0.0), np.maximum(b[core], 0.0)
    return float(np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b)))


def run(
    recording: Recording,
    *,
    modes=MODES,
    methods=tuple(METHODS),
    snr_db=20.0,
    clutter_rank=None,
    step=0.05e-3,
    degrees=None,
):
    """Score every method in every acquisition mode on the same RF, noise and clutter filter.

    ``clutter_rank`` is the number of temporal singular components removed from the channel data before beamforming;
    ``None`` removes two when the recording has tissue and none otherwise. Returns ``(grid, velocity, scores)``: OPW
    velocity scores per mode, and per method and mode the map scores plus its difference from the reference mode.
    """
    ball, sequence, t_start = recording.ball, recording.sequence, recording.t_start
    if clutter_rank is None:
        clutter_rank = 2 if recording.tissue is not None else 0
    grid = volume_grid(ball, step)
    if degrees is None:
        degrees = homogeneity_degree(recording.rc, recording.cr, t_start, sequence, ball, grid, methods)
    rc, cr = total_rf(recording, snr_db)
    velocity, scores, maps = {}, {m: {} for m in methods}, {}
    for mode in modes:
        maps[mode], iq = power_maps(rc, cr, t_start, sequence, mode, grid, methods=methods, clutter_rank=clutter_rank)
        velocity[mode] = score_velocity(iq, ball, sequence, grid)
        for method in methods:
            scores[method][mode] = score_map(maps[mode][method], ball, grid, degrees[method])
    reference = REFERENCE_MODE if REFERENCE_MODE in modes else modes[0]
    for method in methods:
        for mode in modes:
            scores[method][mode]["difference"] = relative_difference(
                maps[mode][method], maps[reference][method], ball, grid
            )
    return grid, velocity, scores


def dmas_subvolumes(iq_rc, iq_cr, start, angles, grid, geom):
    """Complex per-aperture sub-volumes in the style of DMAS, and DMAS-CCF-ACF's real weights.

    For each frame the channel data of each aperture are delayed and summed over the angles, compressed with the
    signed square root (which keeps the phase) and summed over the channels; this is the cross-aperture part of the
    DMAS sum, split by aperture. ``weights`` is the CCF times the ACF of the frame, computed as in DMAS-CCF-ACF from
    the RC frame and the CR frame with the same index. This is a reference implementation that delays one frame at a
    time, so it suits a modest grid. Returns ``(rc, cr, weights)``, each shaped (nx, nz, ny, frames).
    """
    shape = tuple(len(a) for a in grid)
    frames = iq_rc.shape[-1]
    rc, cr = (np.empty((*shape, frames), np.complex64) for _ in range(2))
    weights = np.empty((*shape, frames), np.float32)
    for i in range(frames):
        s_rc, a_rc, n_rc = delay_rca_channel_data(iq_rc[..., i], angles, start, grid, geom, "RC")
        s_cr, a_cr, n_cr = delay_rca_channel_data(iq_cr[..., i], angles, start, grid, geom, "CR")
        rc[..., i] = signed_sqrt(s_rc).sum(axis=-1)
        cr[..., i] = signed_sqrt(s_cr).sum(axis=-1)
        _, w_ccf, w_acf = dmas_ccf_acf_core(s_rc, s_cr, a_rc, a_cr, ccf_norm=n_rc + n_cr)
        weights[..., i] = w_ccf * w_acf
    return rc, cr, weights


def _estimator_scores(velocity, truth, inside, limit):
    """Errors of a velocity map in the ball, split by whether the true velocity exceeds the Kasai Nyquist limit."""
    error = (velocity - truth)[inside]
    fast = np.abs(truth[inside]) > limit
    rmse = lambda e: float(np.sqrt(np.mean(e**2)) * 1e3) if e.size else float("nan")  # noqa: E731
    return dict(
        bias_mm_s=float(error.mean() * 1e3),
        rmse_mm_s=rmse(error),
        rmse_slow_mm_s=rmse(error[~fast]),
        rmse_fast_mm_s=rmse(error[fast]),
        correlation=float(np.corrcoef(truth[inside], velocity[inside])[0, 1]),
        slope=float(np.polyfit(truth[inside], velocity[inside], 1)[0]),
        velocity=velocity,
    )


def velocity_estimators(
    recording: Recording,
    *,
    mode="ideal-15",
    snr_db=20.0,
    clutter_rank=0,
    full_rate_rank=None,
    window=3,
    step=0.05e-3,
    dmas=False,
):
    """Compare axial velocity estimators on the ball, with the apertures staggered as in the XDoppler velocity paper.

    The staggered sequence has a volume period of two frame periods. Returns ``{name: scores}`` for the Kasai estimator
    on the OPW sum of the staggered apertures, the XDoppler estimator without and with spatial averaging, and, as a
    reference, Kasai on OPW at the full frame rate. ``clutter_rank`` is the rank removed from each staggered
    aperture, ``full_rate_rank`` that removed from the full-rate ensemble (default: twice as many, for twice the frames).
    """
    ball, sequence, t_start = recording.ball, recording.sequence, recording.t_start
    if recording.tissue is None:
        clutter_rank = full_rate_rank = 0
    full_rate_rank = 2 * clutter_rank if full_rate_rank is None else full_rate_rank
    grid = volume_grid(ball, step)
    gx, gy, _, radius = _regions(ball, grid)
    inside = radius <= EVALUATION_RADIUS * ball.radius
    truth = ball.axial_velocity(gx, gy)
    rc, cr = total_rf(recording, snr_db)
    f0, period = probe.CENTER_HZ, 2.0 / sequence.prf_hz
    limit = nyquist_velocity(period, f0)
    start, angles = sequence.arrival_start(t_start), sequence.angles
    iq_rc, iq_cr, rate = acquire_staggered(rc, cr, t_start, mode, clutter_rank)
    rc_vol, cr_vol = beamform_apertures(iq_rc, iq_cr, angles, start, grid, _geometry(rate))
    estimates = {
        "Kasai on OPW": kasai_velocity(rc_vol + cr_vol, period, f0),
        "XDoppler": xdoppler_velocity(rc_vol, cr_vol, period, f0, window=1),
        f"XDoppler, {window}x{window}x{window} average": xdoppler_velocity(rc_vol, cr_vol, period, f0, window=window),
    }
    fmas_rc, fmas_cr = beamform_apertures(iq_rc, iq_cr, angles, start, grid, _geometry(rate), method="rc_fmas")
    estimates[f"XDoppler on RC-FMAS, {window}x{window}x{window} average"] = xdoppler_velocity(
        fmas_rc, fmas_cr, period, f0, window=window
    )
    if dmas:
        dmas_rc, dmas_cr, weights = dmas_subvolumes(iq_rc, iq_cr, start, angles, grid, _geometry(rate))
        cube = f"{window}x{window}x{window}"
        estimates[f"XDoppler on DMAS-style, {cube} average"] = xdoppler_velocity(
            dmas_rc, dmas_cr, period, f0, window=window
        )
        root = np.sqrt(weights)  # Weights multiply the correlations, so each signal takes the square root.
        estimates[f"XDoppler on DMAS-style, CCF x ACF weighted, {cube}"] = xdoppler_velocity(
            dmas_rc * root, dmas_cr * root, period, f0, window=window
        )
    full_rc, full_cr, rate = acquire(rc, cr, t_start, mode, full_rate_rank)
    full = beamform_ensemble(full_rc, full_cr, angles, start, grid, _geometry(rate))
    estimates["Kasai on OPW, every frame"] = kasai_velocity(full, 1.0 / sequence.prf_hz, f0)
    scores = {name: _estimator_scores(v, truth, inside, limit) for name, v in estimates.items()}
    for name in scores:
        every_frame = name.endswith("every frame")
        estimator = "kasai" if name.startswith("Kasai") else "xdoppler"
        scores[name]["nyquist_mm_s"] = (
            nyquist_velocity(1.0 / sequence.prf_hz if every_frame else period, f0, estimator=estimator) * 1e3
        )
    return scores, limit


def render_estimators(console, recording: Recording, snr_db, clutter_rank, scores_and_limit):
    scores, limit = scores_and_limit
    ball = recording.ball
    title = (
        f"Axial velocity estimators, edge speed {ball.omega * ball.radius * 1e3:g} mm/s, volume period "
        f"{2e3 / recording.sequence.prf_hz:g} ms, SNR {'none' if snr_db is None else f'{snr_db:g} dB'}"
    )
    if recording.tissue is not None:
        title += f", tissue ({_motion(recording.tissue)}), clutter rank {clutter_rank} per aperture"
    table = Table(title=title)
    for label in ("Estimator", "Nyquist", "Bias", "RMSE", f"RMSE below {limit * 1e3:.1f}", "above", "Corr.", "Slope"):
        table.add_column(label, justify="left" if label == "Estimator" else "right")
    for name, r in scores.items():
        table.add_row(
            name,
            f"{r['nyquist_mm_s']:.1f}",
            f"{r['bias_mm_s']:+.2f}",
            f"{r['rmse_mm_s']:.2f}",
            f"{r['rmse_slow_mm_s']:.2f}",
            f"{r['rmse_fast_mm_s']:.2f}",
            f"{r['correlation']:.3f}",
            f"{r['slope']:.2f}",
        )
    console.print(table)
    console.print(
        "[dim]mm/s inside 0.7 of the ball radius. The first three rows use RC from even frames and CR from odd ones "
        "(volume period of two frames); the last uses every frame. 'Below' and 'above' split the voxels by the "
        "Kasai Nyquist limit of the staggered sequence.[/dim]"
    )


def sweep(recording: Recording, ranks, *, methods=tuple(METHODS), snr_db=20.0, step=0.05e-3):
    """Score every method in the reference mode for each clutter-filter rank, and the ball power each rank leaves.

    ``kept`` is the OPW power in the core relative to the same ball without tissue or filtering. Returns
    ``(velocity, scores, kept)`` keyed by rank.
    """
    ball, sequence, t_start = recording.ball, recording.sequence, recording.t_start
    grid = volume_grid(ball, step)
    degrees = homogeneity_degree(recording.rc, recording.cr, t_start, sequence, ball, grid, methods)
    _, _, _, radius = _regions(ball, grid)
    core = radius <= EVALUATION_RADIUS * ball.radius
    rc, cr = total_rf(Recording(ball, sequence, recording.rc, recording.cr, t_start), snr_db)
    reference = power_maps(rc, cr, t_start, sequence, REFERENCE_MODE, grid, methods=("opw",))[0]["opw"][core].mean()
    velocity, scores, kept = {}, {}, {}
    for rank in ranks:
        _, velocity[rank], scores[rank] = run(
            recording,
            modes=(REFERENCE_MODE,),
            methods=methods,
            snr_db=snr_db,
            clutter_rank=rank,
            step=step,
            degrees=degrees,
        )
        velocity[rank] = velocity[rank][REFERENCE_MODE]
        scores[rank] = {m: r[REFERENCE_MODE] for m, r in scores[rank].items()}
        kept[rank] = float(scores[rank]["opw"]["values"][core].mean() / reference)
    return velocity, scores, kept


VELOCITY_METRICS = ("bias_mm_s", "rmse_mm_s", "correlation", "slope")
MAP_METRICS = ("contrast_db", "dice", "cv", "center_mm", "difference")


def aggregate(runs):
    """Mean and sample standard deviation over recordings of every score.

    ``runs`` holds one ``(velocity, scores)`` pair per recording, as returned by ``run`` after its grid. The result
    maps each mode to ``{metric: (mean, std)}`` for the velocity and each method and mode likewise for the maps.
    """

    def stats(values):
        values = np.asarray(values, float)
        return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0

    velocity = {mode: {m: stats([v[mode][m] for v, _ in runs]) for m in VELOCITY_METRICS} for mode in runs[0][0]}
    scores = {
        method: {
            mode: {
                m: stats([s[method][mode][m] for _, s in runs]) for m in MAP_METRICS if m in runs[0][1][method][mode]
            }
            for mode in by_mode
        }
        for method, by_mode in runs[0][1].items()
    }
    return len(runs), velocity, scores


def render_aggregate(console, recording: Recording, snr_db, clutter_rank, aggregated):
    count, velocity, scores = aggregated
    pm = lambda pair, fmt: (fmt + " ± " + fmt).format(*pair)  # noqa: E731
    title = f"{count} recordings, SNR {'none' if snr_db is None else f'{snr_db:g} dB'}"
    if recording.tissue is not None:
        title += f", tissue ({_motion(recording.tissue)})"
    if clutter_rank:
        title += f", clutter rank {clutter_rank}"
    table = Table(title=f"OPW axial velocity, mean ± std: {title}")
    for label in ("Mode", "Bias mm/s", "RMSE mm/s", "Correlation", "Slope"):
        table.add_column(label, justify="left" if label == "Mode" else "right")
    for mode, r in velocity.items():
        table.add_row(
            mode,
            pm(r["bias_mm_s"], "{:+.2f}"),
            pm(r["rmse_mm_s"], "{:.2f}"),
            pm(r["correlation"], "{:.4f}"),
            pm(r["slope"], "{:.3f}"),
        )
    console.print(table)
    table = Table(title="Frame-reduced maps, mean ± std")
    for label in ("Method", "Mode", "Contrast dB", "Dice", "vs reference"):
        table.add_column(label, justify="left" if label in ("Method", "Mode") else "right")
    for method, by_mode in scores.items():
        for index, (mode, r) in enumerate(by_mode.items()):
            table.add_row(
                METHODS[method] if index == 0 else "",
                mode,
                pm(r["contrast_db"], "{:.1f}"),
                pm(r["dice"], "{:.3f}"),
                "ref" if mode == REFERENCE_MODE else pm(r["difference"], "{:.3f}"),
                end_section=index == len(by_mode) - 1,
            )
    console.print(table)
    console.print(
        "[dim]Each recording is an independent scatterer realisation; std is the sample standard deviation across them.[/dim]"
    )


def _motion(tissue: Tissue):
    """Short description of how a tissue moves."""
    return f"pulsating {tissue.motion_amplitude * 1e6:g} um at {tissue.motion_hz:g} Hz" if tissue.moving else "static"


def render_sweep(console, recording: Recording, snr_db, velocity, scores, kept):
    motion = _motion(recording.tissue)
    ranks = list(velocity)
    table = Table(
        title=f"Clutter rank (components removed), tissue ({motion}), {tissue_to_blood_db(recording):.0f} dB above the ball"
    )
    for label in ("Rank", "Bias mm/s", "RMSE mm/s", "Correlation", "Slope", "Ball power kept"):
        table.add_column(label, justify="right")
    for rank in ranks:
        v = velocity[rank]
        table.add_row(
            str(rank),
            f"{v['bias_mm_s']:+.2f}",
            f"{v['rmse_mm_s']:.2f}",
            f"{v['correlation']:.3f}",
            f"{v['slope']:.2f}",
            f"{kept[rank]:.2f}",
        )
    console.print(table)
    console.print(
        "[dim]OPW axial velocity inside 0.7 of the radius; power kept is OPW core power against the ball alone.[/dim]\n"
    )
    for key, label, fmt in (("contrast_db", "Contrast (dB)", "{:.1f}"), ("dice", "Dice", "{:.2f}")):
        table = Table(title=f"{label} by clutter rank")
        table.add_column("Method")
        for rank in ranks:
            table.add_column(str(rank), justify="right")
        for method in METHODS:
            if method in scores[ranks[0]]:
                table.add_row(METHODS[method], *(fmt.format(scores[rank][method][key]) for rank in ranks))
        console.print(table)


def render(console, recording: Recording, snr_db, clutter_rank, velocity, scores):
    ball, sequence = recording.ball, recording.sequence
    nyquist = SOUND_SPEED * sequence.prf_hz / (4 * probe.CENTER_HZ)
    title = (
        f"{ball.scatterers:,} scatterers, radius {ball.radius * 1e3:g} mm, edge speed {ball.omega * ball.radius * 1e3:g} mm/s "
        f"(Nyquist {nyquist * 1e3:.1f} mm/s), {len(sequence.angles_deg)} angles, {sequence.frames} frames at "
        f"{sequence.prf_hz:g} Hz, SNR {'none' if snr_db is None else f'{snr_db:g} dB'}"
    )
    if recording.tissue is not None:
        title += f", {_motion(recording.tissue)} tissue {tissue_to_blood_db(recording):.0f} dB above the ball"
    if clutter_rank:
        title += f", SVD clutter filter removing {clutter_rank} components"
    table = Table(title=f"OPW axial velocity: {title}")
    for label in ("Mode", "Bias mm/s", "RMSE mm/s", "Correlation", "Slope"):
        table.add_column(label, justify="left" if label == "Mode" else "right")
    for mode, r in velocity.items():
        table.add_row(
            mode, f"{r['bias_mm_s']:+.2f}", f"{r['rmse_mm_s']:.2f}", f"{r['correlation']:.4f}", f"{r['slope']:.3f}"
        )
    console.print(table)
    console.print(
        "[dim]Kasai lag-1 against the rigid-rotation field, inside 0.7 of the radius. Slope is estimated/true velocity.[/dim]\n"
    )
    table = Table(title="Frame-reduced map of each method against the true ball")
    for label in ("Method", "Mode", "d", "Contrast", "Dice", "CV", "Centre mm", f"vs {REFERENCE_MODE}"):
        table.add_column(label, justify="left" if label in ("Method", "Mode") else "right")
    for method, by_mode in scores.items():
        for index, (mode, r) in enumerate(by_mode.items()):
            table.add_row(
                METHODS[method] if index == 0 else "",
                mode,
                f"{r['degree']:.2f}" if index == 0 else "",
                f"{r['contrast_db']:.1f} dB",
                f"{r['dice']:.3f}",
                f"{r['cv']:.2f}",
                f"{r['center_mm']:.3f}" if r["center_mm"] is not None else "-",
                "ref" if mode == REFERENCE_MODE else f"{r['difference']:.3f}",
                end_section=index == len(by_mode) - 1,
            )
    console.print(table)
    console.print(
        "[dim]d: how the map scales with the echo amplitude (2 is power); every score uses the amplitude scale, map**(1/d). "
        "Contrast: core against the background beyond 1.6 radii. CV: speckle variation in the core. Dice: overlap of the "
        "true ball with the voxels within 6 dB of the core median. Centre: distance between the centroids of that "
        "segmentation and of the ball. Last column: relative L2 difference from the same method in "
        f"{REFERENCE_MODE}, inside the core with unit-norm maps. RF from Field II.[/dim]"
    )
