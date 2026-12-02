"""Independent process-based GPU telemetry without exclusive GPU access."""

import csv
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from tempfile import TemporaryFile


@contextmanager
def monitor_gpu(bus: str) -> Iterator[list[list[float]]]:
    """Monitor independently of Python's GIL; other GPU applications are allowed."""
    samples: list[list[float]] = []
    with TemporaryFile() as stats:
        process = subprocess.Popen(
            [
                "stdbuf",
                "-oL",
                "nvidia-smi",
                f"--id={bus}",
                "--query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=250",
            ],
            stdout=stats,
            stderr=subprocess.PIPE,
        )
        try:
            yield samples
        finally:
            errors = []
            if process.poll() is not None:
                errors.append(process.communicate()[1].decode())
            else:
                process.terminate()
                process.communicate()
            stats.seek(0)
            samples.extend([float(value) for value in row] for row in csv.reader(stats.read().decode().splitlines()))
            if errors:
                raise RuntimeError(f"Discarded trial: monitor errors={errors}")
