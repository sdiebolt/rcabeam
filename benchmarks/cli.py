"""Shared workload, rank interval and JSON options for the GPU benchmarks."""

import argparse
import json
from pathlib import Path

DEFAULTS = dict(grid=80, elements=80, angles=16, frames=200, repeat=3)


def workload_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for name, default in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--rank-start", type=int, help="First retained temporal mode (default: frames // 5)")
    parser.add_argument("--rank-stop", type=int, help="Exclusive final rank; defaults to original frame count")
    parser.add_argument("--output", type=Path, help="Save the benchmark report as JSON")
    return parser


def workload(parser, args):
    common = {name: getattr(args, name) for name in DEFAULTS}
    if any(value < (2 if name == "frames" else 1) for name, value in common.items()):
        parser.error("Positive dimensions/repeats and at least two frames required")
    stop = args.frames if args.rank_stop is None else args.rank_stop
    start = args.frames // 5 if args.rank_start is None else args.rank_start
    if not 0 <= start <= stop <= args.frames:
        parser.error("Require 0 <= rank-start <= rank-stop <= frames")
    return common, dict(**common, rank_start=start, rank_stop=stop)


def save_report(report, path):
    if path is not None:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Details saved to {path}")
