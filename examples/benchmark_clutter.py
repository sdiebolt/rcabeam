"""Compare direct SVD and Gram eigendecomposition for GPU clutter filtering."""

from _support.benchmark_cli import save_report, workload, workload_parser


def main(argv=None):
    parser = workload_parser(__doc__)
    parser.add_argument("--extended-clutter", action="store_true", help="Also run the controlled precision sweep")
    args = parser.parse_args(argv)
    _, filtered = workload(parser, args)

    from _support.clutter_benchmark import run

    suites = {"clutter": run(**filtered)}
    if args.extended_clutter:
        from _support.clutter_accuracy import run as check_accuracy

        suites["clutter_accuracy"] = {dtype: check_accuracy(input_dtype=dtype) for dtype in ("complex64", "complex128")}
    report = {"suites": suites}
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
