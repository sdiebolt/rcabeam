# Field II spinning-ball phantom

`examples/spinning_ball.py` simulates a ball of random scatterers rotating about an axis in the x-y plane, images it with
rcabeam, and compares the Doppler velocity with the analytic rigid-rotation field. The RF comes from
[Field II](https://field-ii.dk) (MATLAB), so rcabeam's delay model is not what generated the data.

```bash
export FIELD_II_DIR=/path/to/field_ii          # The unpacked Linux download; it is not redistributed here.
uv run --no-sync examples/spinning_ball.py simulate --workers 24      # The moving ball; about 10-15 minutes on 32 cores.
uv run --no-sync examples/spinning_ball.py add-tissue --workers 24    # Optional static tissue around it; about 10 minutes.
# Pulsating tissue (rigid axial motion) is simulated per frame, so use a sparser box: about 40 minutes on 32 cores.
uv run --no-sync examples/spinning_ball.py add-tissue --density 1500 --amplitude 60 --half-extent-mm 2.4 \
    --motion-um 20 --motion-hz 5 --name tissue_moving --output ~/.cache/rcabeam/spinning_ball/rf_moving.npz
uv run --no-sync examples/spinning_ball.py benchmark                  # Every method, every acquisition mode.
uv run --no-sync examples/spinning_ball.py benchmark --rf rf_moving.npz --clutter-rank 1 2 3 4 6 8   # Rank sweep.
```

`benchmark` beamforms the cached RF with each method and scores it against the true ball:

- **OPW velocity:** Kasai lag-1 axial velocity against the rigid-rotation field (bias, RMSE, correlation, slope).
- **Every method's map:** contrast against the background, overlap (Dice) of the true ball with the voxels within 6 dB of the
  core median, speckle variation, centroid error, and the difference from the same method in the reference mode
  (`ideal-15`). The methods' outputs scale differently with the echo amplitude (OPW is quadratic, DMAS linear), so each
  map is brought to an amplitude scale first, using the exponent measured by doubling the RF.
- **Clutter filter:** with tissue present the channel data are filtered with a joint SVD across frames before beamforming
  (`--clutter-rank`, two components by default). Without it the tissue, about 43 dB above the ball, hides the ball.
  Several ranks give a sweep: velocity error, the share of the ball's power kept, and the contrast and Dice of each method.

- **Model:** 80 + 80 elements at 0.11 mm pitch, rows 8.8 mm long and 0.1 mm wide (the kerf is assumed). Each plane-wave
  transmission is simulated for the row aperture transmitting and the column aperture receiving (RC), and the reverse (CR),
  at every angle and frame. Field II runs at 120 MS/s and the RF is decimated to 60 MS/s (4 x 15 MHz).
- **Pulse:** the impulse response is tuned so the pulse-echo spectrum spans about 9.9-21.3 MHz at -6 dB, centred near 15 MHz.
- **Acquisition modes:** `bs100bw` is direct quadrature sampling (I and Q from consecutive RF samples), `ideal-15` and
  `ideal-30` demodulate by mixing and lowpass filtering.
- **Checked against:** a single point scatterer, which rcabeam's OPW focuses at the true position in every mode.
- **Limits:** frames are fired at once (no motion between angles), the tissue moves rigidly along z only (static, or a sinusoid), so its clutter has a low rank,
  there is no attenuation, and the ball's scatterer density is about 10 per resolution cell. The simulation parameters are in `_support/field_ii.py`.
