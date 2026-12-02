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
from scipy.signal import fftconvolve, firwin, hilbert, resample_poly

from support import probe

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
class Tissue:
    """Static scatterers filling a box around the ball, except inside the ball itself (the lumen).

    ``amplitude`` is the standard deviation of the Gaussian scatterer amplitudes, against 1 for the ball; with the default
    density the tissue echo is about 27 dB above the ball's.
    """

    half_extent: tuple[float, float, float] = (3e-3, 3e-3, 3e-3)  # Around the ball center, in x, y and z.
    density_per_mm3: float = 5000.0
    amplitude: float = 30.0
    seed: int = 11
    chunk: int = 40_000  # Scatterers per Field II job.
    motion_amplitude: float = 0.0  # Rigid axial pulsation in m: z shifts by amplitude * sin(2 pi motion_hz t).
    motion_hz: float = 5.0
    states: int = 11  # Displacements simulated across +/- the amplitude; every frame is interpolated between them.

    @property
    def moving(self):
        return self.motion_amplitude != 0.0

    def displacement(self, t):
        """Axial shift in meters at time ``t``."""
        return self.motion_amplitude * np.sin(2 * np.pi * self.motion_hz * np.asarray(t))

    def state_shifts(self):
        """The simulated displacements; a single zero shift for static tissue."""
        return np.linspace(-self.motion_amplitude, self.motion_amplitude, self.states) if self.moving else np.zeros(1)

    def draw(self, ball: Ball):
        rng = np.random.default_rng(self.seed)
        extent = np.asarray(self.half_extent)
        count = round(self.density_per_mm3 * float(np.prod(2 * extent)) * 1e9)
        points = np.asarray(ball.center) + (rng.random((count, 3)) * 2 - 1) * extent
        points = points[np.linalg.norm(points - np.asarray(ball.center), axis=1) > ball.radius]
        return points, self.amplitude * rng.normal(size=len(points))


@dataclass(frozen=True)
class Sequence:
    """Plane-wave sequence: every frame fires each angle on both apertures (RC then CR)."""

    angles_deg: tuple[float, ...] = tuple(float(a) for a in np.linspace(-8.0, 8.0, 16))
    frames: int = 200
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
        return config, angle + 1, frame, self.time(frame, angle, config)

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

    def time(self, frame, angle, config):
        """Time of a transmission: its frame, plus its position in the frame when ``tx_prf_hz`` is set (zero-based angle)."""
        order = angle * 2 + (config - 1)
        return frame / self.prf_hz + (0.0 if self.tx_prf_hz is None else order / self.tx_prf_hz)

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


def _launch(work_dir, params_name, total, out_name, workers, matlab):
    """Start MATLAB workers on the interleaved jobs of a parameter file; stop each once its marker file appears."""
    matlab = matlab or shutil.which("matlab") or os.environ.get("MATLAB_BIN")
    if not matlab:
        raise FileNotFoundError("MATLAB not found; put it on PATH or set MATLAB_BIN")
    out_dir = work_dir / out_name
    workers = min(workers, total)
    processes = []
    for worker in range(workers):
        jobs = np.arange(worker + 1, total + 1, workers)
        # A job list as a MATLAB expression; `done` markers are named by each worker's first job.
        command = f"addpath('{Path(__file__).parent / 'matlab'}'); simulate_chunk('{work_dir / params_name}', [{' '.join(map(str, jobs))}], '{out_dir}')"
        log = open(work_dir / f"{out_name}_worker_{worker:02d}.log", "w")
        low_priority = (
            [nice, "-n", "10"] if (nice := shutil.which("nice")) else []
        )  # Keep the machine usable meanwhile.
        process = subprocess.Popen(
            [*low_priority, matlab, "-nodisplay", "-nosplash", "-singleCompThread", "-batch", command],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        processes.append((jobs[0], process, log))
    pending = list(processes)
    while pending:
        for item in list(pending):
            first, process, log = item
            if (out_dir / f"done_{first:05d}").exists() or process.poll() is not None:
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


def _common_params(sequence):
    return dict(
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
    )


def simulate(ball: Ball, sequence: Sequence, work_dir, *, workers=24, matlab=None):
    """Run every transmission of the moving ball with Field II in parallel MATLAB processes; finished jobs are skipped."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    config, angle, _, times = sequence.jobs()
    points, amplitudes = ball.draw()
    savemat(
        work_dir / "params.mat",
        dict(
            _common_params(sequence),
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
    return _launch(work_dir, "params.mat", len(times), "tx", workers, matlab)


def _tissue_jobs(tissue: Tissue, ball: Ball, sequence: Sequence):
    """Scatterers and the transmissions of the tissue: one per aperture, angle, displacement state and chunk."""
    points, amplitudes = tissue.draw(ball)
    chunks = [(a, min(a + tissue.chunk, len(points))) for a in range(0, len(points), tissue.chunk)]
    shifts = tissue.state_shifts()
    state, config, angle, chunk = (
        v.ravel()
        for v in np.meshgrid(
            np.arange(len(shifts)), [1, 2], np.arange(len(sequence.angles_deg)), np.arange(len(chunks)), indexing="ij"
        )
    )
    first = np.array([chunks[c][0] + 1 for c in chunk], float)
    last = np.array([chunks[c][1] for c in chunk], float)
    return dict(
        points=points,
        amplitudes=amplitudes,
        config=config,
        angle=angle + 1,
        state=state,
        first=first,
        last=last,
        shifts=shifts[state],
    )


def simulate_tissue(
    tissue: Tissue, ball: Ball, sequence: Sequence, work_dir, *, workers=24, matlab=None, name="tissue"
):
    """Run the tissue with Field II in scatterer chunks, once per displacement state (one if it is static)."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs = _tissue_jobs(tissue, ball, sequence)
    savemat(
        work_dir / f"{name}_params.mat",
        dict(
            _common_params(sequence),
            config=jobs["config"].astype(float),
            angle_index=jobs["angle"].astype(float),
            times=np.zeros(len(jobs["config"])),
            first=jobs["first"],
            last=jobs["last"],
            shifts=jobs["shifts"],
            points=jobs["points"],
            amplitudes=jobs["amplitudes"],
            center=np.asarray(ball.center),
            axis=np.asarray(ball.axis, float),
            omega=0.0,
        ),
    )
    return _launch(work_dir, f"{name}_params.mat", len(jobs["config"]), f"{name}_tx", workers, matlab)


def interpolation_weights(positions, value, order=4):
    """Indices and Lagrange weights of the ``order`` grid ``positions`` nearest to ``value`` (clamped to the grid)."""
    positions = np.asarray(positions, float)
    if len(positions) == 1:
        return np.zeros(1, int), np.ones(1)
    order = min(order, len(positions))
    nearest = int(np.clip(np.searchsorted(positions, value) - order // 2, 0, len(positions) - order))
    indices = np.arange(nearest, nearest + order)
    value = float(np.clip(value, positions[0], positions[-1]))
    weights = np.array(
        [np.prod([(value - positions[k]) / (positions[j] - positions[k]) for k in indices if k != j]) for j in indices]
    )
    return indices, weights


def _decimated(path, t_start, samples, offset_rate=FIELD_II_RATE_HZ):
    """One Field II result placed on the common time axis and decimated to ``RF_RATE_HZ``: (samples, channels)."""
    data = loadmat(path)
    v, t1 = data["v"].astype(np.float64), float(data["t1"].squeeze())
    ratio = round(offset_rate / RF_RATE_HZ)
    offset = round((t1 - t_start) * offset_rate)
    wide = np.zeros((samples * ratio, v.shape[1]))
    lo, hi = max(offset, 0), min(offset + len(v), len(wide))
    if hi > lo:
        wide[lo:hi] = v[lo - offset : hi - offset]
    return resample_poly(wide, 1, ratio, axis=0)


def assemble(ball: Ball, sequence: Sequence, work_dir):
    """Collect the Field II output into RF arrays (samples, channels, angles, frames) at 4 x f0.

    Returns ``(rc, cr, t_start, scale)``: float32 RF, lowpassed and decimated to ``RF_RATE_HZ``, multiplied by ``scale``.
    Field II returns pressure-scale amplitudes (about 1e-26 for a unit scatterer), so the scale brings the ball's RF
    to a peak of ``RF_PEAK``, the full scale of the int16 data of a Verasonics system. Pass the same scale to
    ``assemble_tissue``.
    """
    out_dir = Path(work_dir) / "tx"
    config, angle, frame, _ = sequence.jobs()
    t_start, samples = sequence.window(ball)
    rf = [np.zeros((samples, probe.ELEMENTS, len(sequence.angles_deg), sequence.frames), np.float32) for _ in (0, 1)]
    for job in range(len(config)):
        rf[config[job] - 1][:, :, angle[job] - 1, frame[job]] = _decimated(
            out_dir / f"tx_{job + 1:05d}.mat", t_start, samples
        )
    scale = RF_PEAK / max(np.abs(v).max() for v in rf)
    return rf[0] * np.float32(scale), rf[1] * np.float32(scale), t_start, float(scale)


def assemble_tissue(tissue: Tissue, ball: Ball, sequence: Sequence, work_dir, scale, name="tissue"):
    """RF of the tissue on the ball's time axis and scale: ``(rc, cr)`` shaped (samples, channels, angles[, frames]).

    Moving tissue is simulated at ``tissue.states`` displacements; each transmission is interpolated (cubic Lagrange)
    to the shift the tissue has at that moment.
    """
    out_dir = Path(work_dir) / f"{name}_tx"
    jobs = _tissue_jobs(tissue, ball, sequence)
    t_start, samples = sequence.window(ball)
    shifts = tissue.state_shifts()
    angles = len(sequence.angles_deg)
    states = [np.zeros((len(shifts), samples, probe.ELEMENTS, angles)) for _ in (0, 1)]
    for job in range(len(jobs["config"])):
        states[jobs["config"][job] - 1][jobs["state"][job], :, :, jobs["angle"][job] - 1] += _decimated(
            out_dir / f"tx_{job + 1:05d}.mat", t_start, samples
        )
    if not tissue.moving:
        return tuple((v[0] * scale).astype(np.float32) for v in states)
    rf = [np.zeros((samples, probe.ELEMENTS, angles, sequence.frames), np.float32) for _ in (0, 1)]
    for config in (1, 2):
        for angle in range(angles):
            for frame in range(sequence.frames):
                indices, weights = interpolation_weights(
                    shifts, tissue.displacement(sequence.time(frame, angle, config))
                )
                rf[config - 1][:, :, angle, frame] = (
                    np.tensordot(weights, states[config - 1][indices, :, :, angle], 1) * scale
                )
    return tuple(rf)


def retime(q, delay, taps=16, beta=6.0):
    """Evaluate the sampled signal ``q`` (along its first axis) ``delay`` samples earlier: ``y[n] = q(n - delay)``.

    A Kaiser-windowed sinc with ``taps`` taps; samples beyond either end repeat the nearest one.
    """
    offsets = np.arange(taps) - (taps // 2 - 1)  # Tap j reads q[n + offsets[j]].
    x = -offsets - delay  # Distance of each tap from the point being evaluated.
    window = np.i0(beta * np.sqrt(np.clip(1 - (x / (taps / 2)) ** 2, 0, None))) / np.i0(beta)
    weights = np.sinc(x) * window
    weights /= weights.sum()
    padded = np.pad(q, [(taps // 2 - 1, taps // 2)] + [(0, 0)] * (q.ndim - 1), mode="edge")
    return sum(w * padded[j : j + len(q)] for j, w in enumerate(weights))


def anti_alias(rf, taps=101):
    """Bandpass the RF to the 15 MS/s complex band around the carrier (7.5 to 22.5 MHz) with a zero-phase FIR.

    The Vantage filters before it decimates; without this, energy outside that band folds into direct sampling.
    """
    h = firwin(
        taps, [0.5 * probe.CENTER_HZ, 1.5 * probe.CENTER_HZ], pass_zero=False, fs=RF_RATE_HZ, window=("kaiser", 8.0)
    )
    return fftconvolve(rf, h.reshape(-1, *([1] * (rf.ndim - 1))), mode="same", axes=0).astype(rf.dtype)


def iq_from_rf(rf, t_start, mode):
    """IQ data a Verasonics sampling mode would deliver, from RF sampled at 4 x f0.

    ``bs100bw`` is direct quadrature sampling: I and Q are two successive RF samples, so Q is taken a quarter
    carrier period after I. The suffix ``-aa`` first bandpasses the RF to the sampled band, as the hardware filter does,
    and ``-retimed`` moves Q onto the I instants with a fractional-delay filter (a quarter sample), which rcabeam does
    not do. ``ideal-15`` and ``ideal-30`` demodulate by mixing and lowpass filtering, so
    I and Q are simultaneous, at 15 and 30 MS/s.
    """
    f0 = probe.CENTER_HZ
    if mode.startswith("bs100bw"):
        flags = set(mode.split("-")[1:])
        if not flags <= {"aa", "retimed"}:
            raise ValueError(f"Unknown acquisition mode {mode!r}")
        if "aa" in flags:
            rf = anti_alias(rf)
        usable = rf.shape[0] // 4 * 4
        blocks = rf[:usable].reshape(usable // 4, 4, *rf.shape[1:])
        q = retime(blocks[:, 1].astype(np.float64), 0.25) if "retimed" in flags else blocks[:, 1]
        return (blocks[:, 0] - 1j * q).astype(np.complex64), f0
    if mode == "ideal-15-hilbert":
        # The analytic signal of the bandpassed RF, mixed down and decimated without further filtering: the same band
        # edges as the direct-sampling variants, so what separates them from it is the quadrature lag alone.
        t = t_start + np.arange(rf.shape[0]) / RF_RATE_HZ
        analytic = hilbert(anti_alias(rf), axis=0) * np.exp(-2j * np.pi * f0 * t).reshape(-1, *([1] * (rf.ndim - 1)))
        return analytic[::4].astype(np.complex64), f0
    decimation = {"ideal-15": 4, "ideal-30": 2}.get(mode.removesuffix("-aa"))
    if decimation is None:
        raise ValueError(f"Unknown acquisition mode {mode!r}")
    if mode.endswith("-aa"):
        rf = anti_alias(rf)  # The same bandpass as the direct-sampling variants, for a like-for-like reference.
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


__all__ = [
    "Ball",
    "Sequence",
    "Tissue",
    "assemble",
    "assemble_tissue",
    "field_ii_dir",
    "iq_from_rf",
    "kasai_axial_velocity",
    "simulate",
    "simulate_tissue",
]
