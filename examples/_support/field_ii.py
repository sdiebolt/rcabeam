"""Field II simulation of a spinning ball imaged with a row-column array.

Field II runs in MATLAB, once per plane-wave transmission, with the scatterers rotated rigidly to the
transmission time. Python writes the phantom, launches parallel MATLAB workers, collects their RF and
turns it into the IQ data each Verasonics sampling mode would deliver. Field II is not part of this
repository: download it from https://field-ii.dk and point ``FIELD_II_DIR`` at it.
"""

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import hilbert, resample_poly

from . import probe

SOUND_SPEED = 1540.0
RF_PEAK = 2000.0
FIELD_II_RATE_HZ = 120e6  # Field II quantizes delays to its sampling period, so it runs well above 4 x 15 MHz.
RF_RATE_HZ = 4 * probe.CENTER_HZ  # The ADC rate of the Verasonics BS modes.
ELEMENT_WIDTH_M = 0.10e-3  # Kerf of the RC15gV is not published; 10 µm is assumed.
SUB_ELEMENT_M = 0.4e-3  # Field II sub-element length along the elongated direction (below sqrt(lambda z / pi)).


@dataclass(frozen=True)
class Ball:
    """A rigid ball of random scatterers spinning about an axis through its center.

    Coordinates are ``(x, y, z)`` in meters with z the depth. The axial velocity of a rigid rotation is
    ``v_z = omega (a_x (y - y_c) - a_y (x - x_c))`` for a rotation axis ``a`` in the x-y plane, so it varies
    linearly across the lateral and elevation directions and does not depend on depth.
    """

    center: tuple[float, float, float] = (0.0, 0.0, 8e-3)
    radius: float = 1.0e-3
    scatterers: int = 40_000
    omega: float = 10.0  # rad/s; the edge speed omega * radius is 10 mm/s.
    axis: tuple[float, float, float] = (1.0, 1.0, 0.0)
    seed: int = 7

    @property
    def unit_axis(self):
        axis = np.asarray(self.axis, float)
        return axis / np.linalg.norm(axis)

    def draw(self):
        """Scatterer positions at time zero (N, 3) and Gaussian amplitudes (N,)."""
        rng = np.random.default_rng(self.seed)
        direction = rng.normal(size=(self.scatterers, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = self.radius * rng.random(self.scatterers) ** (1 / 3)
        return np.asarray(self.center) + direction * radius[:, None], rng.normal(size=self.scatterers)

    def axial_velocity(self, x, y):
        """Axial velocity (m/s, positive away from the probe) at lateral x and elevation y, any broadcastable shape."""
        a = self.unit_axis
        return self.omega * (a[0] * (y - self.center[1]) - a[1] * (x - self.center[0]))

    def inside(self, x, y, z):
        return (x - self.center[0]) ** 2 + (y - self.center[1]) ** 2 + (z - self.center[2]) ** 2 <= self.radius**2


@dataclass(frozen=True)
class Sequence:
    """Plane-wave sequence: every frame fires each angle on both apertures (RC then CR)."""

    angles_deg: tuple[float, ...] = (-8.0, -4.0, 0.0, 4.0, 8.0)
    frames: int = 24
    prf_hz: float = 500.0  # Frame (volume) rate; sets the Doppler Nyquist velocity.
    tx_prf_hz: float | None = None  # Transmission rate inside a frame; None fires all of a frame at once.
    # Impulse response: a Gaussian of width ``impulse_width`` / f0 modulated at ``impulse_hz``. These values give
    # a pulse-echo spectrum of 9.9-21.3 MHz at -6 dB (about the probe's 80% bandwidth) centred near 15 MHz;
    # Field II's element response pulls the spectrum down, so the carrier sits above f0.
    impulse_width: float = 2.5
    impulse_hz: float = 20.5e6
    excitation_cycles: float = 1.0

    @property
    def angles(self):
        return np.deg2rad(np.asarray(self.angles_deg, float))

    def jobs(self):
        """Per-transmission arrays: config (1 RC, 2 CR), angle index (1-based), frame, time in seconds."""
        frame, angle, config = np.meshgrid(
            np.arange(self.frames), np.arange(len(self.angles_deg)), [1, 2], indexing="ij"
        )
        frame, angle, config = (v.ravel() for v in (frame, angle, config))
        order = angle * 2 + (config - 1)  # Position of the transmission inside its frame.
        times = frame / self.prf_hz + (0.0 if self.tx_prf_hz is None else order / self.tx_prf_hz)
        return config, angle + 1, frame, times

    def tx_offsets(self, c=SOUND_SPEED):
        """Per-angle transmit offset in seconds: the smallest whole number of carrier periods keeping delays positive."""
        half_aperture = (probe.ELEMENTS - 1) / 2 * probe.PITCH_M
        return np.ceil(half_aperture * np.abs(np.sin(self.angles)) / c * probe.CENTER_HZ - 1e-9) / probe.CENTER_HZ

    def pulse_lag(self):
        """Delay in seconds that Field II adds to every echo: the envelope peak of excitation * impulse * impulse."""
        t = np.arange(-2 / probe.CENTER_HZ, 2 / probe.CENTER_HZ + 0.5 / FIELD_II_RATE_HZ, 1 / FIELD_II_RATE_HZ)
        impulse = np.exp(-((t * probe.CENTER_HZ * self.impulse_width) ** 2)) * np.cos(2 * np.pi * self.impulse_hz * t)
        cycle = np.arange(0, self.excitation_cycles / probe.CENTER_HZ + 0.5 / FIELD_II_RATE_HZ, 1 / FIELD_II_RATE_HZ)
        pulse = np.convolve(np.convolve(np.sin(2 * np.pi * probe.CENTER_HZ * cycle), impulse), impulse)
        return float(np.abs(hilbert(pulse)).argmax() / FIELD_II_RATE_HZ)

    def arrival_start(self, t_start):
        """Per-angle time of the first RF sample on the geometric time-of-flight axis that rcabeam assumes."""
        return t_start - self.pulse_lag() - self.tx_offsets()

    def window(self, ball, c=SOUND_SPEED):
        """First-sample time (a whole number of carrier periods) and sample count that cover the ball's echoes."""
        margin = 1.5e-6
        near = 2 * (ball.center[2] - ball.radius) / c - margin
        far = (
            2 * (ball.center[2] + ball.radius) / c
            + 2 * margin
            + 2 * ball.radius * np.abs(np.tan(self.angles)).max() / c
        )
        start = np.floor(near * probe.CENTER_HZ) / probe.CENTER_HZ  # Whole periods keep I at the carrier's zero phase.
        return start, int(np.ceil((far - start) * RF_RATE_HZ))


def field_ii_dir():
    path = Path(os.environ.get("FIELD_II_DIR", Path.home() / "Documents/Work/field_ii"))
    if not (path / "Mat_field.mexa64").exists():
        raise FileNotFoundError(f"Field II not found in {path}; download it from field-ii.dk and set FIELD_II_DIR")
    return path


def simulate(ball: Ball, sequence: Sequence, work_dir, *, workers=24, matlab=None):
    """Run every transmission with Field II in parallel MATLAB processes; finished jobs are skipped on reruns."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    matlab = matlab or shutil.which("matlab") or os.environ.get("MATLAB_BIN")
    if not matlab:
        raise FileNotFoundError("MATLAB not found; put it on PATH or set MATLAB_BIN")
    config, angle, _, times = sequence.jobs()
    points, amplitudes = ball.draw()
    savemat(
        work_dir / "params.mat",
        dict(
            field_ii_dir=str(field_ii_dir()),
            c=SOUND_SPEED,
            f0=probe.CENTER_HZ,
            fs=FIELD_II_RATE_HZ,
            pitch=probe.PITCH_M,
            n_elements=float(probe.ELEMENTS),  # MATLAB would keep a Python int as int64 and round the products below.
            element_width=ELEMENT_WIDTH_M,
            sub_length=SUB_ELEMENT_M,
            impulse_width=sequence.impulse_width,
            impulse_hz=sequence.impulse_hz,
            excitation_cycles=sequence.excitation_cycles,
            angles=sequence.angles,
            tx_offsets=sequence.tx_offsets(),
            config=config.astype(float),
            angle_index=angle.astype(float),
            times=times,
            points=points,
            amplitudes=amplitudes,
            center=np.asarray(ball.center),
            axis=np.asarray(ball.axis, float),
            omega=ball.omega,
        ),
    )
    out_dir = work_dir / "tx"
    total = len(times)
    workers = min(workers, total)
    processes = []
    for worker in range(workers):
        jobs = np.arange(worker + 1, total + 1, workers)
        command = f"simulate_chunk('{work_dir / 'params.mat'}', [{' '.join(map(str, jobs))}], '{out_dir}')"
        log = open(work_dir / f"worker_{worker:02d}.log", "w")
        processes.append(
            (
                subprocess.Popen(
                    [
                        matlab,
                        "-nodisplay",
                        "-nosplash",
                        "-singleCompThread",
                        "-batch",
                        f"addpath('{Path(__file__).parents[1] / 'field_ii'}'); {command}",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                log,
            )
        )
    pending = list(enumerate(processes))
    while pending:
        for item in list(pending):
            worker, (process, log) = item
            if (out_dir / f"done_{worker + 1:05d}").exists() or process.poll() is not None:
                if process.poll() is None:
                    process.kill()  # Field II can hang while cleaning up after the work is finished.
                process.wait()
                log.close()
                pending.remove(item)
        time.sleep(1.0)
    missing = [j for j in range(1, total + 1) if not (out_dir / f"tx_{j:05d}.mat").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} of {total} transmissions failed; see the worker logs in {work_dir}")
    return out_dir


def assemble(ball: Ball, sequence: Sequence, work_dir):
    """Collect the Field II output into RF arrays (samples, channels, angles, frames) at 4 x f0.

    Returns ``(rc, cr, t_start)`` as float32 RF; Field II output is lowpassed and decimated to ``RF_RATE_HZ``.
    Field II returns pressure-scale amplitudes (about 1e-26 for a unit scatterer), so the RF is scaled to a peak of
    ``RF_PEAK``, the full scale of the int16 data of a Verasonics system.
    """
    out_dir = Path(work_dir) / "tx"
    config, angle, frame, _ = sequence.jobs()
    t_start, samples = sequence.window(ball)
    ratio = round(FIELD_II_RATE_HZ / RF_RATE_HZ)
    rf = [np.zeros((samples, probe.ELEMENTS, len(sequence.angles_deg), sequence.frames), np.float32) for _ in (0, 1)]
    for job in range(len(config)):
        data = loadmat(out_dir / f"tx_{job + 1:05d}.mat")
        v, t1 = data["v"].astype(np.float64), float(data["t1"].squeeze())
        offset = round((t1 - t_start) * FIELD_II_RATE_HZ)
        wide = np.zeros((samples * ratio, v.shape[1]))
        lo, hi = max(offset, 0), min(offset + len(v), len(wide))
        if hi > lo:
            wide[lo:hi] = v[lo - offset : hi - offset]
        rf[config[job] - 1][:, :, angle[job] - 1, frame[job]] = resample_poly(wide, 1, ratio, axis=0)
    scale = RF_PEAK / max(np.abs(v).max() for v in rf)
    return rf[0] * np.float32(scale), rf[1] * np.float32(scale), t_start


def iq_from_rf(rf, t_start, mode):
    """IQ data a Verasonics sampling mode would deliver, from RF sampled at 4 x f0.

    ``bs100bw`` is direct quadrature sampling: I and Q are two successive RF samples, so Q is taken a quarter
    carrier period after I. ``ideal-15`` and ``ideal-30`` demodulate by mixing and lowpass filtering, so I and Q
    are simultaneous, at 15 and 30 MS/s.
    """
    f0 = probe.CENTER_HZ
    if mode == "bs100bw":
        usable = rf.shape[0] // 4 * 4
        blocks = rf[:usable].reshape(usable // 4, 4, *rf.shape[1:])
        return (blocks[:, 0] - 1j * blocks[:, 1]).astype(np.complex64), f0
    decimation = {"ideal-15": 4, "ideal-30": 2}.get(mode)
    if decimation is None:
        raise ValueError(f"Unknown acquisition mode {mode!r}")
    t = t_start + np.arange(rf.shape[0]) / RF_RATE_HZ
    mixed = 2 * rf * np.exp(-2j * np.pi * f0 * t).reshape(-1, *([1] * (rf.ndim - 1)))
    return resample_poly(mixed, 1, decimation, axis=0).astype(np.complex64), RF_RATE_HZ / decimation


def kasai_axial_velocity(iq, prf_hz, f0=probe.CENTER_HZ, c=SOUND_SPEED):
    """Axial velocity (m/s, positive away from the probe) from the lag-1 autocorrelation over the last axis.

    The beamformed IQ carries the phase ``exp(-j 2 pi f0 tau)`` with ``tau = 2 z / c``, so a scatterer moving away
    at ``v`` advances the phase by ``-4 pi f0 v / (c prf)`` per frame.
    """
    lag1 = np.sum(iq[..., 1:] * np.conj(iq[..., :-1]), axis=-1)
    return -c * prf_hz * np.angle(lag1) / (4 * np.pi * f0)


__all__ = ["Ball", "Sequence", "assemble", "field_ii_dir", "iq_from_rf", "kasai_axial_velocity", "simulate"]
