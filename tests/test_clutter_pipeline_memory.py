"""A pipeline that runs out of memory must hand its device memory back."""

import importlib
from pathlib import Path

import pytest


@pytest.mark.cuda_extension
def test_failed_pipeline_releases_its_private_pool(monkeypatch):
    cp = pytest.importorskip("cupy")
    pytest.importorskip("rcabeam._cuda_impl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    pipeline = importlib.import_module("_support.clutter_pipeline")

    def allocate_then_fail(pool, *args, **kwargs):
        with cp.cuda.using_allocator(lambda size: pool.malloc(size)):
            held = cp.ones(2**26, cp.float32)  # 256 MiB, still referenced by this frame's traceback.
            raise cp.cuda.memory.OutOfMemoryError(held.nbytes, 0)

    monkeypatch.setattr(pipeline, "_filtered_opw", allocate_then_fail)
    cp.cuda.Stream.null.synchronize()
    before = cp.cuda.runtime.memGetInfo()[0]
    for _ in range(3):
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            pipeline.filtered_opw()
    # Without the release, each failure would keep 256 MiB, so three would keep 768 MiB.
    assert before - cp.cuda.runtime.memGetInfo()[0] < 128 * 2**20
