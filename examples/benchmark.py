"""Benchmark RCA reconstruction, clutter filtering and two-stage approximations."""

import importlib
import math
from pathlib import Path

from _support import probe
from _support.benchmark_cli import save_report, workload, workload_parser
from _support.report import build_report, compare, load, render
from rich.console import Console

SUITES = ("reconstruction", "pipeline", "xdoppler-rc-fmas", "st-sw", "dmas")


def main(argv=None):
    """Validate options before importing GPU suites; write one aggregate report."""
    parser = workload_parser(__doc__)
    parser.add_argument(
        "--density", type=float, nargs="+", default=[8, 16, 32], help="Two-stage OPW samples per wavelength"
    )
    parser.add_argument("--frame-chunk", type=int, default=32, help="Two-stage pipeline chunk; default: 32")
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "linear", "cubic"),
        default="linear",
        help="Fast-time interpolation of the unfiltered methods and filtered XDoppler, RC-FMAS, St-SW and DMAS",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=tuple(probe.SAMPLING_MODES),
        default=probe.DEFAULT_MODE,
        help="Verasonics IQ sampling mode of the RC15gV probe: BS100BW is 15 MS/s, NS200BW is 30 MS/s",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="Compare two saved reports (from --output) instead of running a benchmark",
    )
    parser.add_argument("--dmas-frame-chunk", type=int, default=128, help="Frames per hybrid DMAS batch (default: 128)")
    args = parser.parse_args(argv)
    if args.compare:
        try:
            before, after = (load(path) for path in args.compare)
            compare(Console(), before, after, labels=tuple(path.name for path in args.compare))
        except (OSError, ValueError) as error:  # ValueError includes malformed JSON.
            parser.error(str(error))
        return None
    common, filtered = workload(parser, args)
    common, filtered = (dict(d, sampling_mode=args.sampling_mode) for d in (common, filtered))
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
            result = importlib.import_module("_support.rca_benchmark").main(**common, interpolation=args.interpolation)
        elif suite == "pipeline":
            result = importlib.import_module("_support.two_stage_clutter").run(
                **filtered, density=args.density, frame_chunk=args.frame_chunk
            )
        else:
            options = dict(family=suite, **filtered, interpolation=args.interpolation)
            if suite == "dmas":
                options["frame_chunk"] = args.dmas_frame_chunk
            result = importlib.import_module("_support.approximation_benchmark").run(**options)
        report["suites"][suite] = result
    suites = report["suites"]
    shape = suites.get("reconstruction", {}).get("shape")
    description = dict(
        common,
        rank_start=filtered["rank_start"],
        rank_stop=filtered["rank_stop"],
        interpolation=args.interpolation,
        densities=args.density,
        frame_chunk=args.frame_chunk,
        dmas_frame_chunk=args.dmas_frame_chunk,
        grid_shape=" x ".join(map(str, shape)) if shape else f"{args.grid} lateral",
    )
    report = build_report(suites, description, report["targets"])
    render(Console(), report)
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
