"""GPU telemetry sampled by nvidia-smi in a separate process, so other GPU programs may run."""

import csv
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from tempfile import TemporaryFile

# Report key of the samples; its name lists the columns.
TELEMETRY_KEY = "telemetry_clock_mhz_power_w_temperature_c_utilization_percent"


def _parse(text):
    """Numeric rows; nvidia-smi writes "[N/A]" for unsupported fields, and such rows are dropped."""
    rows = []
    for row in csv.reader(text.splitlines()):
        try:
            values = [float(value) for value in row]
        except ValueError:
            continue
        if len(values) == 4:
            rows.append(values)
    return rows


@contextmanager
def monitor_gpu(bus: str) -> Iterator[list[list[float]]]:
    """Sample the GPU every 250 ms while the block runs.

    Parameters
    ----------
    bus : str
        PCI bus ID of the GPU.

    Yields
    ------
    list of list of float
        Filled on exit with (SM clock MHz, power W, temperature °C, utilization %) rows.

    Raises
    ------
    RuntimeError
        nvidia-smi stopped early while the block succeeded.
    """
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
            stopped = process.poll() is not None
            if not stopped:
                process.terminate()
            error = process.communicate()[1].decode()
            stats.seek(0)
            samples.extend(_parse(stats.read().decode()))
        # Only reached when the block succeeded, so a monitor failure never hides the block's own error.
        if stopped:
            raise RuntimeError(f"GPU monitor failed: {error.strip()}")
