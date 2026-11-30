"""Benchmark RCA reconstruction, clutter filtering and two-stage approximations."""

import importlib
import math

from _support.benchmark_cli import save_report, workload, workload_parser

SUITES = ("reconstruction", "pipeline", "xdoppler-rc-fmas", "st-sw", "dmas")


def main(argv=None):
    """Validate options before importing GPU suites; write one aggregate report."""
    parser = workload_parser(__doc__)
    parser.add_argument(
        "--density", type=float, nargs="+", default=[8, 16, 32], help="Two-stage OPW samples per wavelength"
    )
    parser.add_argument("--frame-chunk", type=int, default=32, help="Two-stage pipeline chunk; default: 32")
    parser.add_argument("--dmas-frame-chunk", type=int, default=128, help="Frames per hybrid DMAS batch (default: 128)")
    args = parser.parse_args(argv)
    common, filtered = workload(parser, args)
    if args.angles < 2:
        parser.error("St-SW requires at least two angles")
    if min(args.frame_chunk, args.dmas_frame_chunk) < 1:
        parser.error("Frame chunks must be positive")
    if any(not math.isfinite(d) or d < 2 for d in args.density) or len(set(args.density)) != len(args.density):
        parser.error("Densities must be unique, finite and >=2")

    report = {
        "suites": {},
        "targets": {"frames": 200, "prf_hz": 500, "reconstruction_only_ms": 400, "complete_pipeline_ms": 400},
    }
    for suite in SUITES:
        if suite == "reconstruction":
            result = importlib.import_module("_support.rca_benchmark").main(**common)
        elif suite == "pipeline":
            result = importlib.import_module("_support.two_stage_clutter").run(
                **filtered, density=args.density, frame_chunk=args.frame_chunk
            )
        else:
            options = dict(family=suite, **filtered)
            if suite == "dmas":
                options["frame_chunk"] = args.dmas_frame_chunk
            result = importlib.import_module("_support.approximation_benchmark").run(**options)
        report["suites"][suite] = result
    print(
        "Targets for 200 frames / 500 Hz: 400 ms reconstruction-only; 400 ms complete pipeline including filtering/transfers."
    )
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
