"""Benchmark the RCA beamformers, each with SVD channel clutter filtering, on one synthetic scene."""

import importlib
from pathlib import Path

from _support import probe
from _support.benchmark_cli import save_report, workload, workload_parser
from _support.report import build_report, compare, load, render
from rich.console import Console

SUITES = ("pipeline", "xdoppler-rc-fmas", "st-sw", "dmas")
PIPELINE_FRAME_CHUNK = 32  # Unused by conventional OPW; the pipeline suite still takes one.


def main(argv=None):
    """Validate options before importing GPU suites; write one aggregate report."""
    parser = workload_parser(__doc__)
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "linear", "cubic"),
        default="linear",
        help="Fast-time interpolation of XDoppler, RC-FMAS, St-SW and DMAS (OPW and hybrid DMAS use linear)",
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
    if args.dmas_frame_chunk < 1:
        parser.error("The DMAS frame chunk must be positive")

    report = {
        "suites": {},
        "targets": {"frames": 200, "prf_hz": 500, "budget_ms": 400},
    }
    for suite in SUITES:
        if suite == "pipeline":
            result = importlib.import_module("_support.two_stage_clutter").run(
                **filtered, density=[], frame_chunk=PIPELINE_FRAME_CHUNK
            )
        else:
            options = dict(family=suite, **filtered, interpolation=args.interpolation)
            if suite == "dmas":
                options["frame_chunk"] = args.dmas_frame_chunk
            result = importlib.import_module("_support.approximation_benchmark").run(**options)
        report["suites"][suite] = result
    suites = report["suites"]
    shape = suites.get("pipeline", {}).get("grid")
    description = dict(
        common,
        rank_start=filtered["rank_start"],
        rank_stop=filtered["rank_stop"],
        interpolation=args.interpolation,
        dmas_frame_chunk=args.dmas_frame_chunk,
        grid_shape=" x ".join(map(str, shape)) if shape else f"{args.grid} lateral",
    )
    report = build_report(suites, description, report["targets"])
    render(Console(), report)
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
