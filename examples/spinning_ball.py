"""Spinning-ball Doppler phantom: simulate with Field II, then beamform with rcabeam and score the velocity."""

import argparse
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
    sim.add_argument("--frames", type=int, default=24)
    sim.add_argument("--prf", type=float, default=500.0, help="Frame rate in Hz")
    tissue = sub.add_parser(
        "add-tissue", help="Simulate static tissue around the cached ball and add it to the recording"
    )
    tissue.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    tissue.add_argument("--workers", type=int, default=24)
    tissue.add_argument("--density", type=float, default=5000.0, help="Scatterers per mm^3")
    tissue.add_argument(
        "--amplitude", type=float, default=30.0, help="Tissue scatterer amplitude against 1 for the ball"
    )
    bench = sub.add_parser("benchmark", help="Beamform the cached RF in every acquisition mode and score every method")
    bench.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    bench.add_argument(
        "--snr-db", type=float, default=20.0, help="RF noise below the ball's echo; 0 or less disables it"
    )
    bench.add_argument("--clutter-rank", type=int, help="Temporal components removed (default: 2 with tissue, else 0)")
    bench.add_argument(
        "--modes", nargs="+", default=["ideal-15", "bs100bw"], choices=["ideal-15", "ideal-30", "bs100bw"]
    )
    bench.add_argument("--output", type=Path, help="Save the maps as .npz")
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if min(args.workers, args.scatterers, args.frames) < 1 or args.radius_mm <= 0 or args.prf <= 0:
            parser.error("Workers, scatterers, frames, radius and PRF must be positive")
        from _support import field_ii, spinning_ball

        ball = field_ii.Ball(radius=args.radius_mm * 1e-3, scatterers=args.scatterers, omega=args.omega)
        sequence = field_ii.Sequence(frames=args.frames, prf_hz=args.prf)
        field_ii.simulate(ball, sequence, args.work_dir, workers=args.workers)
        rc, cr, t_start, _ = field_ii.assemble(ball, sequence, args.work_dir)
        spinning_ball.save(args.work_dir / "rf.npz", spinning_ball.Recording(ball, sequence, rc, cr, t_start))
        print(f"Saved {args.work_dir / 'rf.npz'}")
        return None

    if args.command == "add-tissue":
        if args.workers < 1 or args.density <= 0 or args.amplitude <= 0:
            parser.error("Workers, density and amplitude must be positive")
        from _support import field_ii, spinning_ball

        path = args.work_dir / "rf.npz"
        recording = spinning_ball.load(path)
        tissue = field_ii.Tissue(density_per_mm3=args.density, amplitude=args.amplitude)
        field_ii.simulate_tissue(tissue, recording.ball, recording.sequence, args.work_dir, workers=args.workers)
        _, _, _, scale = field_ii.assemble(recording.ball, recording.sequence, args.work_dir)
        tissue_rc, tissue_cr = field_ii.assemble_tissue(
            tissue, recording.ball, recording.sequence, args.work_dir, scale
        )
        spinning_ball.save(
            path,
            spinning_ball.Recording(
                *(getattr(recording, f) for f in ("ball", "sequence", "rc", "cr", "t_start")),
                tissue,
                tissue_rc,
                tissue_cr,
            ),
        )
        print(f"Saved {path} with tissue")
        return None

    from _support import spinning_ball
    from rich.console import Console

    recording = spinning_ball.load(args.work_dir / "rf.npz")
    snr_db = args.snr_db if args.snr_db > 0 else None
    rank = args.clutter_rank if args.clutter_rank is not None else (2 if recording.tissue is not None else 0)
    grid, velocity, scores = spinning_ball.run(recording, modes=tuple(args.modes), snr_db=snr_db, clutter_rank=rank)
    spinning_ball.render(Console(), recording, snr_db, rank, velocity, scores)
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
