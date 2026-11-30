"""Host maps from the conventional and approximate St-SW and DMAS methods."""

from rcabeam.dmas_hybrid import HybridDmasWorkspace
from rcabeam.two_stage import TwoStageStswWorkspace

from .scene import native_maps


def stsw_maps(raw, angles, grid, geom, planes, interpolation="linear"):
    import cupy as cp

    if planes == 0:
        return native_maps(raw, grid, geom, angles, "st_sw", interpolation)
    ws = TwoStageStswWorkspace(raw[0].shape, angles, 2e-6, grid, geom, n_planes=planes)
    weight, power = ws.reconstruct(*raw)
    return cp.asnumpy(power), cp.asnumpy(weight)


def hybrid_dmas(raw, angles, grid, geom, *, frame_chunk=32):
    import cupy as cp

    workspace = HybridDmasWorkspace(raw[0].shape, angles, 2e-6, grid, geom, frame_chunk=frame_chunk)
    return cp.asnumpy(workspace.reconstruct(*raw))
