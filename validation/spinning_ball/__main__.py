"""Spinning-ball Doppler phantom: simulate it with Field II, then beamform and score it with rcabeam.

Subcommands: simulate, add-tissue, score and velocity (see validation/spinning_ball/README.md).
"""

import argparse
import dataclasses
from pathlib import Path

from validation.spinning_ball.analysis import ALL_MODES, MODES

DEFAULT_DIR = Path.home() / ".cache" / "rcabeam" / "spinning_ball"


class _Help(argparse.ArgumentDefaultsHelpFormatter):
    """Show the defaults of options that have one."""

    def _get_help_string(self, action):
        if action.default in (None, False):
            return action.help
        return super()._get_help_string(action)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        return sub.add_parser(name, help=help, formatter_class=_Help)

    sim = command("simulate", "Simulate the spinning ball with Field II (needs MATLAB and FIELD_II_DIR)")
    sim.add_argument("--work-dir", type=Path, default=DEFAULT_DIR, help="Cache of the Field II results and rf.npz")
    sim.add_argument("--workers", type=int, default=24, help="Parallel MATLAB processes")
    sim.add_argument("--scatterers", type=int, default=40_000, help="Scatterers in the ball")
    sim.add_argument("--radius-mm", type=float, default=1.0, help="Ball radius")
    sim.add_argument("--omega", type=float, default=10.0, help="Angular velocity in rad/s")
    sim.add_argument("--frames", type=int, default=200, help="Frames (volumes)")
    sim.add_argument("--angles", type=int, default=16, help="Plane-wave angles between -8 and 8 degrees")
    sim.add_argument("--prf", type=float, default=500.0, help="Frame rate in Hz")
    sim.add_argument("--seed", type=int, default=7, help="Seed of the scatterer positions and amplitudes")

    tissue = command("add-tissue", "Simulate tissue around the cached ball and add it to the recording")
    tissue.add_argument("--work-dir", type=Path, default=DEFAULT_DIR, help="Folder of the simulated ball")
    tissue.add_argument("--workers", type=int, default=24, help="Parallel MATLAB processes")
    tissue.add_argument("--seed", type=int, default=11, help="Seed of the tissue scatterers")
    tissue.add_argument("--density", type=float, default=5000.0, help="Scatterers per mm^3")
    tissue.add_argument("--amplitude", type=float, default=30.0, help="Scatterer amplitude, against 1 for the ball")
    tissue.add_argument("--half-extent-mm", type=float, default=3.0, help="Half width of the tissue box")
    tissue.add_argument("--motion-um", type=float, default=0.0, help="Axial pulsation amplitude; 0 is static")
    tissue.add_argument("--motion-hz", type=float, default=5.0, help="Pulsation frequency")
    tissue.add_argument("--states", type=int, default=11, help="Displacements simulated for pulsating tissue")
    tissue.add_argument("--name", default="tissue", help="Prefix of the tissue files in the work directory")
    tissue.add_argument("--output", type=Path, help="Recording to write (default: update rf.npz)")

    score = command("score", "Beamform the recording in each acquisition mode and score every method")
    score.add_argument(
        "--work-dir", type=Path, nargs="+", help="Recording folders (default: the cache); several average"
    )
    score.add_argument("--rf", default="rf.npz", help="Recording in each work directory")
    score.add_argument("--snr-db", type=float, default=20.0, help="RF noise below the ball's echo; 0 disables it")
    score.add_argument(
        "--clutter-rank", type=int, nargs="+", help="Components removed (default: 2 with tissue, else 0); several sweep"
    )
    score.add_argument("--modes", nargs="+", default=list(MODES), choices=ALL_MODES, help="IQ modes")
    score.add_argument("--no-tissue", action="store_true", help="Ignore the tissue in the recording")
    score.add_argument("--output", type=Path, help="Save the maps as .npz (one recording and rank only)")

    velocity = command("velocity", "Compare the Kasai and XDoppler velocity estimators with staggered apertures")
    velocity.add_argument("--work-dir", type=Path, default=DEFAULT_DIR, help="Folder of the recording")
    velocity.add_argument("--rf", default="rf.npz", help="Recording in the work directory")
    velocity.add_argument("--snr-db", type=float, default=20.0, help="RF noise below the ball's echo; 0 disables it")
    velocity.add_argument("--clutter-rank", type=int, default=0, help="Components removed from each aperture")
    velocity.add_argument("--window", type=int, default=3, help="Side of the XDoppler averaging cube, in voxels")
    velocity.add_argument("--mode", default="ideal-15", choices=ALL_MODES, help="IQ mode")
    velocity.add_argument("--no-tissue", action="store_true", help="Ignore the tissue in the recording")
    velocity.add_argument("--step-mm", type=float, default=0.05, help="Voxel size of the imaging grid")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if min(args.workers, args.scatterers, args.frames, args.angles) < 1 or args.radius_mm <= 0 or args.prf <= 0:
            parser.error("Workers, scatterers, frames, angles, radius and PRF must be positive")
        import numpy as np

        from validation.spinning_ball import analysis, field_ii

        ball = field_ii.Ball(radius=args.radius_mm * 1e-3, scatterers=args.scatterers, omega=args.omega, seed=args.seed)
        angles = tuple(float(a) for a in np.linspace(-8.0, 8.0, args.angles))
        sequence = field_ii.Sequence(angles_deg=angles, frames=args.frames, prf_hz=args.prf)
        field_ii.simulate(ball, sequence, args.work_dir, workers=args.workers)
        rc, cr, t_start, scale = field_ii.assemble(ball, sequence, args.work_dir)
        analysis.save(args.work_dir / "rf.npz", analysis.Recording(ball, sequence, rc, cr, t_start, scale=scale))
        print(f"Saved {args.work_dir / 'rf.npz'}")
        return None

    if args.command == "add-tissue":
        if args.workers < 1 or args.density <= 0 or args.amplitude <= 0:
            parser.error("Workers, density and amplitude must be positive")
        # Cubic interpolation between displacements needs four of them.
        if args.states < (4 if args.motion_um else 1):
            parser.error("--states must be at least 4 for pulsating tissue (cubic interpolation), else at least 1")
        from validation.spinning_ball import analysis, field_ii

        path = args.work_dir / "rf.npz"
        recording = analysis.load(path)
        ball, sequence = recording.ball, recording.sequence
        if args.half_extent_mm * 1e-3 <= ball.radius:
            parser.error(f"--half-extent-mm must exceed the ball radius, {ball.radius * 1e3:g} mm")
        extent = args.half_extent_mm * 1e-3
        tissue = field_ii.Tissue(
            half_extent=(extent, extent, extent),
            density_per_mm3=args.density,
            amplitude=args.amplitude,
            motion_amplitude=args.motion_um * 1e-6,
            motion_hz=args.motion_hz,
            states=args.states,
            seed=args.seed,
            # Pulsating tissue already multiplies the jobs by --states, so it uses fewer, larger chunks.
            chunk=60_000 if args.motion_um else 40_000,
        )
        field_ii.simulate_tissue(tissue, ball, sequence, args.work_dir, workers=args.workers, name=args.name)
        # Recordings saved before the scale was stored need the ball reassembled to recover it.
        scale = recording.scale or field_ii.assemble(ball, sequence, args.work_dir)[3]
        tissue_rc, tissue_cr = field_ii.assemble_tissue(tissue, ball, sequence, args.work_dir, scale, name=args.name)
        output = args.output or path
        recording = dataclasses.replace(recording, tissue=tissue, tissue_rc=tissue_rc, tissue_cr=tissue_cr, scale=scale)
        analysis.save(output, recording)
        print(f"Saved {output} with tissue")
        return None

    from rich.console import Console

    from validation.spinning_ball import analysis

    def load(work_dir):
        recording = analysis.load(work_dir / args.rf)
        if args.no_tissue:
            recording = dataclasses.replace(recording, tissue=None, tissue_rc=None, tissue_cr=None)
        return recording

    snr_db = args.snr_db if args.snr_db > 0 else None
    console = Console()

    if args.command == "velocity":
        if args.window < 1 or args.clutter_rank < 0 or args.step_mm <= 0:
            parser.error("The window and voxel size must be positive and the clutter rank non-negative")
        recording = load(args.work_dir)
        result = analysis.velocity_estimators(
            recording,
            mode=args.mode,
            snr_db=snr_db,
            clutter_rank=args.clutter_rank,
            window=args.window,
            step=args.step_mm * 1e-3,
        )
        analysis.render_estimators(console, recording, snr_db, args.clutter_rank, result)
        return result

    recordings = [load(work_dir) for work_dir in args.work_dir or [DEFAULT_DIR]]
    recording = recordings[0]
    sweep = args.clutter_rank is not None and len(args.clutter_rank) > 1
    if args.output and (sweep or len(recordings) > 1):
        parser.error("--output saves the maps of one recording at one clutter rank")
    if sweep:
        if recording.tissue is None:
            parser.error("A clutter-rank sweep needs a recording with tissue")
        if len(recordings) > 1:
            parser.error("A clutter-rank sweep takes one recording; give one rank to average several")
        analysis.render_sweep(console, recording, snr_db, *analysis.sweep(recording, args.clutter_rank, snr_db=snr_db))
        return None
    rank = args.clutter_rank[0] if args.clutter_rank else (2 if recording.tissue is not None else 0)
    modes = tuple(args.modes)
    if len(recordings) > 1:
        runs = [analysis.run(each, modes=modes, snr_db=snr_db, clutter_rank=rank)[1:] for each in recordings]
        analysis.render_aggregate(console, recording, snr_db, rank, analysis.aggregate(runs))
        return None
    grid, velocity, scores = analysis.run(recording, modes=modes, snr_db=snr_db, clutter_rank=rank)
    analysis.render(console, recording, snr_db, rank, velocity, scores)
    if args.output:
        import numpy as np

        np.savez(
            args.output,
            grid_x=grid[0],
            grid_z=grid[1],
            grid_y=grid[2],
            **{f"velocity_{mode}": r["velocity"] for mode, r in velocity.items()},
            **{f"{method}_{mode}": r["values"] for method, by_mode in scores.items() for mode, r in by_mode.items()},
        )
    return velocity, scores


if __name__ == "__main__":
    main()
