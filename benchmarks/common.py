"""Command-line options, clutter-filter variants and small helpers shared by the benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULTS = dict(grid=80, elements=80, angles=16, frames=200, repeat=3)
HELP = dict(
    grid="lateral grid points per axis",
    elements="elements per aperture",
    angles="steering angles per aperture",
    frames="ensemble length",
    repeat="timed trials per method",
)
# Clutter filters: direct SVD or Gram eigendecomposition (EVD), in complex128 or complex64.
VARIANTS = ("svd128", "svd64", "gram128", "gram64")


def workload_parser(description):
    """Parser with the workload, rank and output options.

    Parameters
    ----------
    description : str
        Help text of the command.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description=description)
    for name, default in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=int, default=default, help=f"{HELP[name]} (default: {default})")
    parser.add_argument("--rank-start", type=int, help="first kept SVD mode (default: frames // 5)")
    parser.add_argument("--rank-stop", type=int, help="one past the last kept SVD mode (default: frames)")
    parser.add_argument("--output", type=Path, help="save the report as JSON")
    return parser


def workload(parser, args):
    """Validated workload options, with the rank defaults filled in.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser from `workload_parser`, used to report errors.
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    dict
        The `DEFAULTS` keys plus ``rank_start`` and ``rank_stop``.
    """
    options = {name: getattr(args, name) for name in DEFAULTS}
    if any(value < (2 if name == "frames" else 1) for name, value in options.items()):
        parser.error("Positive dimensions/repeats and at least two frames required")
    stop = args.frames if args.rank_stop is None else args.rank_stop
    start = args.frames // 5 if args.rank_start is None else args.rank_start
    if not 0 <= start <= stop <= args.frames:
        parser.error("Require 0 <= rank-start <= rank-stop <= frames")
    return options | dict(rank_start=start, rank_stop=stop)


def save_report(report, path):
    """Write the report as strict JSON, if a path is given.

    Parameters
    ----------
    report : dict
        The report.
    path : pathlib.Path or None
        Destination.
    """
    if path is not None:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Details saved to {path}")


def failed(record):
    """Whether a result record says the case was skipped or failed."""
    return "skipped" in record or "failed" in record


def precision(variant):
    """CuPy precision of a `VARIANTS` entry."""
    return "complex64" if variant.endswith("64") else "complex128"


def label(variant):
    """Display name of a `VARIANTS` entry, such as "EVD64"."""
    return variant.upper().replace("GRAM", "EVD")


def power(iq):
    """Power Doppler: mean squared magnitude over the last (frame) axis."""
    return np.mean(np.abs(iq.astype(np.complex128)) ** 2, axis=-1)


def relative_l2(actual, expected):
    """Relative L2 error, or None when the reference is zero."""
    norm = np.linalg.norm(expected)
    return float(np.linalg.norm(actual - expected) / norm) if norm else None
