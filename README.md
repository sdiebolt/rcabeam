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
| `"dmas"` | DMAS-CCF-ACF; returns the mean of its real weighted response, not power. |
| `"dmas_hybrid"` | Faster approximation of DMAS-CCF-ACF using half-sample delay tables and axial cubic splines (`rcabeam.dmas.hybrid`). |

`dmas_hybrid` is an approximation, experimental and unvalidated on acquired data.

**Dual-stage extrapolation.** `dmas_hybrid` beamforms one reference elevation plane per aperture and extrapolates it with the row-column mapping of [Præsius et al., IEEE TUFFC 72(1), 2025](https://doi.org/10.1109/TUFFC.2024.3509683). That mapping is derived for defocused emissions. For plane waves its path error grows away from the reference plane (about 0.3 wavelengths at 15 MHz and ±4 mm elevation), which is part of this method's error. The same idea applied to OPW was no faster than OPW (the per-depth receive apertures force each plane to be recomputed about 12 times) and gave 20–25% blood IQ error on the benchmark scene, so a two-stage OPW and St-SW were removed.

## Usage

Inputs are complex64 `(samples, channels, angles, frames)` arrays (frames last, contiguous). The grid is `(x, z, y)` vectors in meters, angles are in radians and `t_start` is the first-sample time in seconds.

```python
from rcabeam import RCAGeometry, beamform_ensemble, ensemble_pd_from_channels

geom = RCAGeometry(x_elements, y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
iq = beamform_ensemble(rc, cr, angles, t_start, (x, z, y), geom)  # adds a frame axis
```

- **Clutter filtering:** `svd_clutter_filter(iq, rank_start=...)` before `power_doppler`. For XDoppler, filter the separate RC/CR ensembles from `beamform_apertures`, then take `abs(mean(r * q.conj(), axis=-1))`. GPU filters are in `rcabeam.gpu_clutter`. To filter channel data, estimate the basis on `rcabeam.fast_time_window` (the samples that map to the imaged depths) and apply it to all samples; echoes from outside the volume otherwise take singular components.
- **Interpolation:** `interpolation="linear"` (default), `"nearest"` or `"cubic"` (Catmull-Rom) sets how channel IQ is interpolated in fast time. Cubic is about 1.5x slower and much more accurate when the IQ rate is close to the signal bandwidth; `validation/interpolation.py` quantifies this.
- **int16 input:** `OpwWorkspace.pack_int16` takes Verasonics BS-mode data, interleaved int16 `(I, Q)` shaped `(samples, channels, angles, frames, 2)`, and converts it to `I - jQ` on the GPU, halving the transfer. I and Q are taken as simultaneous, but the BS modes sample Q a quarter carrier period after I; `rcabeam.iq` describes what this assumes and how large the effect was on a Field II phantom (velocity unchanged; with strong tissue clutter and an SVD filter, maps 4-13% different and about 3 dB less contrast).
- **Backscatter tensor imaging:** `rcabeam.bti` estimates the in-plane fiber orientation of a kernel from RC and CR channel data. `bti_coherence(rc, cr, angles, t_start, geom, x_index, y_index, depths, subaperture=..., method="fmas")` returns the 2-D coherence map of FMAS-BTI or Cross-BTI, and `tensor_orientation` its fiber direction and anisotropy. Build `geom` with `fnumber=None`, and choose the sub-aperture for your probe and depth; `validation/bti.py` checks both estimators on simulated fiber phantoms, and `validation/bti_compare.py` compares them with the published RCA-BTI alternatives (rotated RCA, rotated linear probe, sub-plane-wave vector sum).
- **Repeated acquisitions:** `rcabeam.gpu.OpwWorkspace` reuses device buffers. Native callers can use the [C API](include/rcabeam.h).

## Layout

- `examples/`: how to use the library (`quickstart.py`, the napari viewer).
- `benchmarks/`: how fast it is, per method and for the full pipeline including clutter filtering.
- `validation/`: how accurate it is, against ground truth and against independent simulators (Field II).
- `support/`: the RC15gV probe, scenes and GPU monitor shared by the above. `tools/`: small utilities.

Run everything from the repository root as a module, or through `just`:

```bash
uv run --no-sync python -m examples.quickstart                       # Locate a simulated point scatterer.
uv run --no-sync python -m examples.visualize                        # All methods in napari.
uv run --no-sync python -m benchmarks.timing --output after.json     # Full pipeline (upload, SVD filter, beamform), every method.
uv run --no-sync python -m benchmarks.timing --compare before.json after.json   # Per-method changes, no GPU needed.
uv run --no-sync python -m benchmarks.clutter                        # GPU clutter filters against the SVD reference.
uv run --no-sync python -m validation.interpolation                  # Interpolation error against the IQ sampling rate.
uv run --no-sync python -m validation.spinning_ball score            # Field II spinning ball; see validation/spinning_ball/README.md.
uv run --no-sync python -m validation.bti                            # BTI fiber orientation on simulated fiber phantoms.
uv run --no-sync python -m validation.bti_compare --output bti.json  # Against the published RCA-BTI methods (about 30 min on a CPU).
```

Use `--help` on any of them for options. Benchmarks use a synthetic RC15gV scene and need a GPU with several GiB free; on a 12 GiB card, close other GPU programs first.
