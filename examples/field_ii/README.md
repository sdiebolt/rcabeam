# Field II spinning-ball phantom

`examples/spinning_ball.py` simulates a ball of random scatterers rotating about an axis in the x-y plane, images it with
rcabeam, and compares the Doppler velocity with the analytic rigid-rotation field. The RF comes from
[Field II](https://field-ii.dk) (MATLAB), so rcabeam's delay model is not what generated the data.

```bash
export FIELD_II_DIR=/path/to/field_ii          # The unpacked Linux download; it is not redistributed here.
uv run --no-sync examples/spinning_ball.py simulate --workers 24    # About 10 minutes on 32 cores.
uv run --no-sync examples/spinning_ball.py benchmark
```

- **Model:** 80 + 80 elements at 0.11 mm pitch, rows 8.8 mm long and 0.1 mm wide (the kerf is assumed). Each plane-wave
  transmission is simulated for the row aperture transmitting and the column aperture receiving (RC), and the reverse (CR),
  at every angle and frame. Field II runs at 120 MS/s and the RF is decimated to 60 MS/s (4 x 15 MHz).
- **Pulse:** the impulse response is tuned so the pulse-echo spectrum spans about 9.9-21.3 MHz at -6 dB, centred near 15 MHz.
- **Acquisition modes:** `bs100bw` is direct quadrature sampling (I and Q from consecutive RF samples), `ideal-15` and
  `ideal-30` demodulate by mixing and lowpass filtering.
- **Checked against:** a single point scatterer, which rcabeam's OPW focuses at the true position in every mode.
- **Limits:** frames are fired at once (no motion between angles), there is no attenuation or static tissue, and the
  scatterer density is about 10 per resolution cell. The simulation parameters are in `_support/field_ii.py`.
