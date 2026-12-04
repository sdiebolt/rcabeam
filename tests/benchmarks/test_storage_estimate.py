"""The storage estimate follows the probe's IQ sampling mode."""

import pytest

from benchmarks import storage_estimate


def test_iq_rate_follows_the_sampling_mode(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    storage_estimate.main(["--minutes", "1"])
    text = capsys.readouterr().out
    assert "raw IQ int16 BS100BW" in text and "IQ at 15 MS/s" in text
    storage_estimate.main(["--sampling-mode", "NS200BW"])
    assert "IQ at 30 MS/s" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["--minutes", "0"], ["--grid", "0"], ["--min-depth", "1"]])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit, match="2"):
        storage_estimate.main(args)
