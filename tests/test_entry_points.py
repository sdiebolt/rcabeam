"""Every runnable module is importable without a GPU and exposes a ``main``."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "benchmarks.timing",
        "benchmarks.clutter",
        "validation.interpolation",
        "validation.spinning_ball.__main__",
        "validation.bti",
        "validation.bti_compare",
        "examples.visualize",
        "tools.storage_estimate",
    ],
)
def test_entry_module_has_a_main(module):
    assert callable(importlib.import_module(module).main)
