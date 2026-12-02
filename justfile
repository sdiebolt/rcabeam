# Common tasks. Everything runs from the repository root through uv.

default: test

test:
    uv run --no-sync pytest -q

lint:
    uvx ruff check src tests benchmarks validation examples tools support
    uvx ruff format --check src tests benchmarks validation examples tools support

fmt:
    uvx ruff format src tests benchmarks validation examples tools support

# Examples.
quickstart:
    uv run --no-sync python -m examples.quickstart

visualize *args:
    uv run --no-sync python -m examples.visualize {{args}}

# Benchmarks: how fast.
bench *args:
    uv run --no-sync python -m benchmarks.timing {{args}}

bench-clutter *args:
    uv run --no-sync python -m benchmarks.clutter {{args}}

# Validation: how accurate, against ground truth.
validate-interpolation *args:
    uv run --no-sync python -m validation.interpolation {{args}}

validate-ball *args:
    uv run --no-sync python -m validation.spinning_ball {{args}}

validate-bti *args:
    uv run --no-sync python -m validation.bti {{args}}

compare-bti *args:
    uv run --no-sync python -m validation.bti_compare {{args}}

lint:
    uv run --no-sync prek run --all-files
