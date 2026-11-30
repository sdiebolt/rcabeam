# rcabeam

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24571234.svg)](https://doi.org/10.5281/zenodo.24571234)

Experimental row-column-array (RCA) ultrasound beamforming in CUDA, with Python bindings and NumPy references. Validated on synthetic acquisitions only; performance and weak-flow sensitivity on acquired data are open questions.

## Install

Requires Python 3.11+, a CUDA toolkit and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --extra gpu --group dev
uv run --no-sync pytest -q
```

Add `--extra viewer` for the napari viewer. Without CUDA, use `uv sync --locked --no-install-project --group dev` and `PYTHONPATH=src uv run --no-sync python -m pytest -q`.

## Beamformers

Select one with `method=`; each takes RC and CR channel data.

| `method` | Description |
|---|---|
| `"opw"` | Orthogonal plane-wave compounding of both apertures (default). |
| `"xdoppler"` | RC and CR compounded separately; power is `abs(mean(rc * conj(cr)))` over frames. |
| `"rc_fmas"` | Signed square root of each angle's channel sum before compounding, then RC × CR. |
| `"st_sw"` | XDoppler weighted by spatiotemporal similarity between 2–4 interleaved angle subsets. |
| `"st_sw_baseband"` | Faster approximation of two-subset St-SW. |
| `"dmas"` | DMAS-CCF-ACF; returns the mean of its real weighted response, not power. |
| `"dmas_hybrid"` | Faster approximation of DMAS-CCF-ACF using half-sample delay tables and axial cubic splines. |

Approximate methods are experimental and unvalidated on acquired data. `rcabeam.two_stage` also provides an approximate OPW (about 7.7% power error on the benchmark scene).

## Usage

Inputs are complex64 `(samples, channels, angles, frames)` arrays (frames last, contiguous). The grid is `(x, z, y)` vectors in meters, angles are in radians and `t_start` is the first-sample time in seconds.

```python
from rcabeam import RCAGeometry, beamform_ensemble, ensemble_pd_from_channels

geom = RCAGeometry(x_elements, y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
iq = beamform_ensemble(rc, cr, angles, t_start, (x, z, y), geom)  # adds a frame axis
```

- **Clutter filtering:** `svd_clutter_filter(iq, rank_start=...)` before `power_doppler`. For XDoppler, filter the separate RC/CR ensembles from `beamform_apertures`, then take `abs(mean(r * q.conj(), axis=-1))`. GPU filters are in `rcabeam.gpu_clutter`.
- **Interpolation:** `interpolation="linear"` (default), `"nearest"` or `"cubic"` (Catmull-Rom) sets how channel IQ is interpolated in fast time. Cubic is about 1.5x slower and much more accurate when the IQ rate is close to the signal bandwidth; `examples/benchmark_interpolation.py` quantifies this.
- **int16 input:** `OpwWorkspace.pack_int16` takes Verasonics BS-mode data, interleaved int16 `(I, Q)` shaped `(samples, channels, angles, frames, 2)`, and converts it to `I - jQ` on the GPU, halving the transfer. rcabeam takes I and Q as simultaneous, but the BS modes output them from two successive RF samples, so Q is acquired a quarter carrier period after I. This assumes the envelope changes slowly over that quarter period: accurate near the carrier, less so at the edges of a wide band. In a power Doppler simulation with an 80 % bandwidth pulse it changed the absolute map by about 15 % and the relative activation by well under 1 % (median); this is from simulation, not recorded data.
- **Repeated acquisitions:** `rcabeam.gpu.OpwWorkspace` reuses device buffers. Native callers can use the [C API](include/rcabeam.h).

## Examples

```bash
uv run --no-sync examples/benchmark.py --output after.json   # time all methods and save a report
uv run --no-sync examples/benchmark.py --compare before.json after.json   # per-method changes, no GPU needed
uv run --no-sync examples/visualize.py   # five point targets in napari
```

Use `--help` on any script for options.

## Citing

Cite the archived version you used; see [CITATION.cff](CITATION.cff).
