"""Spinning-ball Doppler phantom: simulate with Field II, then beamform with rcabeam and score the velocity."""

import argparse
from pathlib import Path

DEFAULT_DIR = Path.home() / ".cache" / "rcabeam" / "spinning_ball"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("simulate", help="Run Field II (needs MATLAB and FIELD_II_DIR) and cache the RF")
    sim.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    sim.add_argument("--workers", type=int, default=24, help="Parallel MATLAB processes")
    sim.add_argument("--scatterers", type=int, default=40_000)
    sim.add_argument("--radius-mm", type=float, default=1.0)
    sim.add_argument("--omega", type=float, default=10.0, help="Angular velocity in rad/s")
    sim.add_argument("--frames", type=int, default=24)
    sim.add_argument("--prf", type=float, default=500.0, help="Frame rate in Hz")
    bench = sub.add_parser("benchmark", help="Beamform the cached RF in every acquisition mode and score the velocity")
    bench.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    bench.add_argument("--snr-db", type=float, default=20.0, help="RF signal-to-noise ratio; 0 or less disables noise")
    bench.add_argument("--output", type=Path, help="Save the velocity and power maps as .npz")
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if min(args.workers, args.scatterers, args.frames) < 1 or args.radius_mm <= 0 or args.prf <= 0:
            parser.error("Workers, scatterers, frames, radius and PRF must be positive")
        from _support import field_ii, spinning_ball

        ball = field_ii.Ball(radius=args.radius_mm * 1e-3, scatterers=args.scatterers, omega=args.omega)
        sequence = field_ii.Sequence(frames=args.frames, prf_hz=args.prf)
        field_ii.simulate(ball, sequence, args.work_dir, workers=args.workers)
        rc, cr, t_start = field_ii.assemble(ball, sequence, args.work_dir)
        spinning_ball.save(args.work_dir / "rf.npz", ball, sequence, rc, cr, t_start)
        print(f"Saved {args.work_dir / 'rf.npz'}")
        return None

    from _support import spinning_ball
    from rich.console import Console

    ball, sequence, rc, cr, t_start = spinning_ball.load(args.work_dir / "rf.npz")
    snr_db = args.snr_db if args.snr_db > 0 else None
    grid, rows = spinning_ball.run(rc, cr, t_start, ball, sequence, snr_db=snr_db)
    spinning_ball.render(Console(), ball, sequence, snr_db, rows)
    if args.output:
        import numpy as np

        np.savez(
            args.output,
            grid_x=grid[0],
            grid_z=grid[1],
            grid_y=grid[2],
            **{f"{mode}_{name}": r[name] for mode, r in rows.items() for name in ("velocity", "power")},
        )
    return rows


if __name__ == "__main__":
    main()
