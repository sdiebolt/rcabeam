"""Spinning-ball Doppler phantom: simulate with Field II, then beamform with rcabeam and score every method.

Run it as ``python -m validation.spinning_ball {simulate,add-tissue,score}``.
"""

import argparse
import dataclasses
from pathlib import Path

DEFAULT_DIR = Path.home() / ".cache" / "rcabeam" / "spinning_ball"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser(
        "simulate", help="Run Field II (needs MATLAB and FIELD_II_DIR) for the moving ball and cache the RF"
    )
    sim.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    sim.add_argument("--workers", type=int, default=24, help="Parallel MATLAB processes")
    sim.add_argument("--scatterers", type=int, default=40_000)
    sim.add_argument("--radius-mm", type=float, default=1.0)
    sim.add_argument("--omega", type=float, default=10.0, help="Angular velocity in rad/s")
    sim.add_argument("--frames", type=int, default=200)
    sim.add_argument("--angles", type=int, default=16, help="Plane-wave angles between -8 and 8 degrees")
    sim.add_argument("--prf", type=float, default=500.0, help="Frame rate in Hz")
    sim.add_argument("--seed", type=int, default=7, help="Seed of the scatterer positions and amplitudes")
    tissue = sub.add_parser(
        "add-tissue", help="Simulate tissue (static or pulsating) around the cached ball and add it to the recording"
    )
    tissue.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    tissue.add_argument("--workers", type=int, default=24)
    tissue.add_argument("--seed", type=int, default=11, help="Seed of the tissue scatterers")
    tissue.add_argument("--density", type=float, default=5000.0, help="Scatterers per mm^3")
    tissue.add_argument(
        "--amplitude", type=float, default=30.0, help="Tissue scatterer amplitude against 1 for the ball"
    )
    tissue.add_argument(
        "--half-extent-mm", type=float, default=3.0, help="Half width of the tissue box around the ball"
    )
    tissue.add_argument(
        "--motion-um", type=float, default=0.0, help="Rigid axial pulsation amplitude; 0 keeps it static"
    )
    tissue.add_argument("--motion-hz", type=float, default=5.0)
    tissue.add_argument(
        "--states", type=int, default=11, help="Displacements simulated; frames are interpolated between them"
    )
    tissue.add_argument("--name", default="tissue", help="Prefix of the tissue files in the work directory")
    tissue.add_argument("--output", type=Path, help="Recording to write (default: update rf.npz)")
    velocity = sub.add_parser(
        "velocity", help="Compare the Kasai and the paper's XDoppler velocity estimators with the apertures staggered"
    )
    velocity.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    velocity.add_argument("--rf", default="rf.npz", help="Recording in the work directory")
    velocity.add_argument("--snr-db", type=float, default=20.0)
    velocity.add_argument("--clutter-rank", type=int, default=0, help="Components removed from each staggered aperture")
    velocity.add_argument("--window", type=int, default=3, help="Spatial averaging cube of the XDoppler estimator")
    velocity.add_argument(
        "--mode", default="ideal-15", choices=["ideal-15", "bs100bw", "bs100bw-aa", "bs100bw-aa-retimed"]
    )
    velocity.add_argument("--no-tissue", action="store_true", help="Ignore the tissue in the recording")
    velocity.add_argument(
        "--dmas", action="store_true", help="Also score the DMAS-style sub-volumes (slow; use --step-mm 0.1)"
    )
    velocity.add_argument("--step-mm", type=float, default=0.05, help="Voxel size of the imaging grid")
    score = sub.add_parser("score", help="Beamform the cached RF in every acquisition mode and score every method")
    score.add_argument(
        "--work-dir", type=Path, nargs="+", default=[DEFAULT_DIR], help="Several recordings (seeds) give mean and std"
    )
    score.add_argument(
        "--snr-db", type=float, default=20.0, help="RF noise below the ball's echo; 0 or less disables it"
    )
    score.add_argument("--rf", default="rf.npz", help="Recording in the work directory")
    score.add_argument(
        "--clutter-rank",
        type=int,
        nargs="+",
        help="Temporal components removed (default: 2 with tissue, else 0); several give a sweep",
    )
    score.add_argument(
        "--modes",
        nargs="+",
        default=["ideal-15", "bs100bw"],
        choices=["ideal-15", "ideal-30", "bs100bw", "bs100bw-retimed", "bs100bw-aa", "bs100bw-aa-retimed"],
    )
    score.add_argument("--no-tissue", action="store_true", help="Ignore the tissue in the recording")
    score.add_argument("--output", type=Path, help="Save the maps as .npz")
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if min(args.workers, args.scatterers, args.frames, args.angles) < 1 or args.radius_mm <= 0 or args.prf <= 0:
            parser.error("Workers, scatterers, frames, angles, radius and PRF must be positive")
        import numpy as np

        from validation.spinning_ball import analysis as spinning_ball
        from validation.spinning_ball import field_ii

        ball = field_ii.Ball(radius=args.radius_mm * 1e-3, scatterers=args.scatterers, omega=args.omega, seed=args.seed)
        angles = tuple(float(a) for a in np.linspace(-8.0, 8.0, args.angles))
        sequence = field_ii.Sequence(angles_deg=angles, frames=args.frames, prf_hz=args.prf)
        field_ii.simulate(ball, sequence, args.work_dir, workers=args.workers)
        rc, cr, t_start, _ = field_ii.assemble(ball, sequence, args.work_dir)
        spinning_ball.save(args.work_dir / "rf.npz", spinning_ball.Recording(ball, sequence, rc, cr, t_start))
        print(f"Saved {args.work_dir / 'rf.npz'}")
        return None

    if args.command == "add-tissue":
        if args.workers < 1 or args.density <= 0 or args.amplitude <= 0:
            parser.error("Workers, density and amplitude must be positive")
        from validation.spinning_ball import analysis as spinning_ball
        from validation.spinning_ball import field_ii

        path = args.work_dir / "rf.npz"
        recording = spinning_ball.load(path)
        extent = args.half_extent_mm * 1e-3
        tissue = field_ii.Tissue(
            half_extent=(extent, extent, extent),
            density_per_mm3=args.density,
            amplitude=args.amplitude,
            motion_amplitude=args.motion_um * 1e-6,
            motion_hz=args.motion_hz,
            states=args.states,
            seed=args.seed,
            chunk=60_000 if args.motion_um else 40_000,
        )
        args_rest = (recording.ball, recording.sequence, args.work_dir)
        field_ii.simulate_tissue(tissue, *args_rest[:2], args.work_dir, workers=args.workers, name=args.name)
        _, _, _, scale = field_ii.assemble(*args_rest)
        tissue_rc, tissue_cr = field_ii.assemble_tissue(tissue, *args_rest, scale, name=args.name)
        output = args.output or path
        spinning_ball.save(
            output,
            spinning_ball.Recording(
                *(getattr(recording, f) for f in ("ball", "sequence", "rc", "cr", "t_start")),
                tissue,
                tissue_rc,
                tissue_cr,
            ),
        )
        print(f"Saved {output} with tissue")
        return None

    from rich.console import Console

    from validation.spinning_ball import analysis as spinning_ball

    if args.command == "velocity":
        if args.window < 1 or args.clutter_rank < 0 or args.step_mm <= 0:
            parser.error("The window and voxel size must be positive and the clutter rank non-negative")
        recording = spinning_ball.load(args.work_dir / args.rf)
        if args.no_tissue:
            recording = dataclasses.replace(recording, tissue=None, tissue_rc=None, tissue_cr=None)
        snr_db = args.snr_db if args.snr_db > 0 else None
        result = spinning_ball.velocity_estimators(
            recording,
            mode=args.mode,
            snr_db=snr_db,
            clutter_rank=args.clutter_rank,
            window=args.window,
            step=args.step_mm * 1e-3,
            dmas=args.dmas,
        )
        spinning_ball.render_estimators(Console(), recording, snr_db, args.clutter_rank, result)
        return result

    recordings = []
    for work_dir in args.work_dir:
        recording = spinning_ball.load(work_dir / args.rf)
        if args.no_tissue:
            recording = dataclasses.replace(recording, tissue=None, tissue_rc=None, tissue_cr=None)
        recordings.append(recording)
    recording = recordings[0]
    snr_db = args.snr_db if args.snr_db > 0 else None
    console = Console()
    sweep = args.clutter_rank and len(args.clutter_rank) > 1
    if sweep:
        if recording.tissue is None:
            parser.error("A clutter-rank sweep needs a recording with tissue")
        if len(recordings) > 1:
            parser.error("A clutter-rank sweep takes one recording; give one rank to average several")
        spinning_ball.render_sweep(
            console, recording, snr_db, *spinning_ball.sweep(recording, args.clutter_rank, snr_db=snr_db)
        )
        return None
    rank = args.clutter_rank[0] if args.clutter_rank else (2 if recording.tissue is not None else 0)
    if len(recordings) > 1:
        runs = [
            spinning_ball.run(each, modes=tuple(args.modes), snr_db=snr_db, clutter_rank=rank)[1:]
            for each in recordings
        ]
        spinning_ball.render_aggregate(console, recording, snr_db, rank, spinning_ball.aggregate(runs))
        return None
    grid, velocity, scores = spinning_ball.run(recording, modes=tuple(args.modes), snr_db=snr_db, clutter_rank=rank)
    spinning_ball.render(console, recording, snr_db, rank, velocity, scores)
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
