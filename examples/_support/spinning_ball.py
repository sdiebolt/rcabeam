"""Beamform simulated spinning-ball RF with rcabeam and compare the Doppler velocity with the analytic field.

The RF comes from Field II (see ``field_ii.py``). Each acquisition mode converts the same RF to IQ the way the
Vantage would: ``bs100bw`` is direct quadrature sampling at 15 MS/s, whose Q sample is taken a quarter carrier period
after I, and ``ideal-15`` and ``ideal-30`` demodulate by mixing and lowpass filtering at 15 and 30 MS/s.
"""

import json
from dataclasses import asdict

import numpy as np
from rich.table import Table

from rcabeam import RCAGeometry, beamform_ensemble

from . import probe
from .field_ii import SOUND_SPEED, Ball, Sequence, iq_from_rf, kasai_axial_velocity

MODES = ("ideal-30", "ideal-15", "bs100bw")
EVALUATION_RADIUS = 0.7  # Fraction of the ball radius scored; the point-spread function blurs the edge.


def save(path, ball: Ball, sequence: Sequence, rc, cr, t_start):
    """Write the RF and the parameters that generated it."""
    meta = json.dumps(dict(ball=asdict(ball), sequence=asdict(sequence)))
    np.savez(path, rc=rc, cr=cr, t_start=t_start, meta=meta)


def load(path):
    """Read ``save`` output: ``(ball, sequence, rc, cr, t_start)``."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        ball = Ball(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["ball"].items()})
        sequence = Sequence(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["sequence"].items()})
        return ball, sequence, data["rc"], data["cr"], float(data["t_start"])


def add_noise(rc, cr, snr_db, seed=0):
    """Add white RF noise at a signal-to-noise ratio of the mean RF power; the same noise is used by every mode."""
    if snr_db is None:
        return rc, cr
    power = float(np.mean(np.concatenate([rc.ravel(), cr.ravel()]) ** 2))
    sigma = np.sqrt(power / 10 ** (snr_db / 10))
    rng = np.random.default_rng(seed)
    return tuple((v + sigma * rng.standard_normal(v.shape)).astype(np.float32) for v in (rc, cr))


def volume_grid(ball: Ball, step=0.05e-3, half_extent=1.6):
    """Imaging grid ``(x, z, y)`` around the ball, ``half_extent`` radii to each side."""
    half = half_extent * ball.radius
    count = round(2 * half / step) + 1
    axis = lambda c: c + np.linspace(-half, half, count)  # noqa: E731
    return axis(ball.center[0]), axis(ball.center[2]), axis(ball.center[1])


def reconstruct(rc, cr, t_start, sequence: Sequence, mode, grid, *, fnumber=1.0):
    """Beamformed IQ ``(x, z, y, frames)`` of one acquisition mode."""
    iq_rc, rate = iq_from_rf(rc, t_start, mode)
    iq_cr, _ = iq_from_rf(cr, t_start, mode)
    pos = (np.arange(probe.ELEMENTS) - (probe.ELEMENTS - 1) / 2) * probe.PITCH_M
    geom = RCAGeometry(x_el=pos, y_el=pos, fs=rate, f_demod=probe.CENTER_HZ, fnumber=fnumber, c=SOUND_SPEED)
    return beamform_ensemble(
        np.ascontiguousarray(iq_rc),
        np.ascontiguousarray(iq_cr),
        sequence.angles,
        sequence.arrival_start(t_start),
        grid,
        geom,
    )


def score(iq, ball: Ball, sequence: Sequence, grid):
    """Velocity and power errors of one reconstruction inside the evaluated part of the ball."""
    x, z, y = grid
    gx, gz, gy = np.meshgrid(x, z, y, indexing="ij")
    inside = ((gx - ball.center[0]) ** 2 + (gy - ball.center[1]) ** 2 + (gz - ball.center[2]) ** 2) <= (
        EVALUATION_RADIUS * ball.radius
    ) ** 2
    truth = ball.axial_velocity(gx, gy)
    velocity = kasai_axial_velocity(iq, sequence.prf_hz)
    power = np.mean(np.abs(iq) ** 2, axis=-1)
    error = (velocity - truth)[inside]
    slope = np.polyfit(truth[inside], velocity[inside], 1)[0]
    outside = ~inside & (
        ((gx - ball.center[0]) ** 2 + (gy - ball.center[1]) ** 2 + (gz - ball.center[2]) ** 2) > (2 * ball.radius) ** 2
    )
    return dict(
        bias_mm_s=float(error.mean() * 1e3),
        rmse_mm_s=float(np.sqrt(np.mean(error**2)) * 1e3),
        correlation=float(np.corrcoef(truth[inside], velocity[inside])[0, 1]),
        slope=float(slope),
        power_inside=float(power[inside].mean()),
        contrast_db=float(10 * np.log10(power[inside].mean() / power[outside].mean())),
        velocity=velocity,
        power=power,
    )


def run(rc, cr, t_start, ball: Ball, sequence: Sequence, *, modes=MODES, snr_db=20.0, step=0.05e-3):
    """Score every acquisition mode on the same noisy RF. The maps are kept under ``maps`` for display."""
    grid = volume_grid(ball, step)
    rc, cr = add_noise(rc, cr, snr_db)
    rows = {}
    for mode in modes:
        result = score(reconstruct(rc, cr, t_start, sequence, mode, grid), ball, sequence, grid)
        rows[mode] = result
    reference = rows.get("ideal-15") or next(iter(rows.values()))
    for result in rows.values():
        result["power_vs_ideal_15"] = result["power_inside"] / reference["power_inside"]
    return grid, rows


def render(console, ball: Ball, sequence: Sequence, snr_db, rows):
    nyquist = SOUND_SPEED * sequence.prf_hz / (4 * probe.CENTER_HZ)
    table = Table(
        title=f"Spinning ball: {ball.scatterers:,} scatterers, radius {ball.radius * 1e3:g} mm, "
        f"edge speed {ball.omega * ball.radius * 1e3:g} mm/s (Nyquist {nyquist * 1e3:.1f} mm/s), "
        f"{len(sequence.angles_deg)} angles, {sequence.frames} frames at {sequence.prf_hz:g} Hz, "
        f"SNR {'none' if snr_db is None else f'{snr_db:g} dB'}"
    )
    for label in ("Mode", "Bias mm/s", "RMSE mm/s", "Correlation", "Slope", "Power", "Contrast"):
        table.add_column(label, justify="left" if label == "Mode" else "right")
    for mode, r in rows.items():
        table.add_row(
            mode,
            f"{r['bias_mm_s']:+.2f}",
            f"{r['rmse_mm_s']:.2f}",
            f"{r['correlation']:.4f}",
            f"{r['slope']:.3f}",
            f"{r['power_vs_ideal_15']:.3f}x",
            f"{r['contrast_db']:.1f} dB",
        )
    console.print(table)
    console.print(
        "[dim]Axial velocity (Kasai lag-1) against the rigid-rotation field, inside 0.7 of the ball radius. "
        "Slope is the fitted estimated/true velocity; power is the mean |IQ|^2 relative to ideal-15; contrast is "
        "inside against more than two radii away. RF simulated with Field II.[/dim]"
    )
