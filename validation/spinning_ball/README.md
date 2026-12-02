# Field II spinning-ball phantom

`python -m validation.spinning_ball` simulates a ball of random scatterers rotating about an axis in the x-y plane, images it with
rcabeam, and compares the Doppler velocity with the analytic rigid-rotation field. The RF comes from
[Field II](https://field-ii.dk) (MATLAB), so rcabeam's delay model is not what generated the data.

```bash
export FIELD_II_DIR=/path/to/field_ii          # The unpacked Linux download; it is not redistributed here.
uv run --no-sync python -m validation.spinning_ball simulate --workers 24      # The moving ball: 16 angles, 200 frames; hours (see below).
uv run --no-sync python -m validation.spinning_ball add-tissue --workers 24    # Optional static tissue around it.
# Pulsating tissue (rigid axial motion) is simulated at 11 displacements and interpolated per frame.
uv run --no-sync python -m validation.spinning_ball add-tissue --density 1500 --amplitude 60 --half-extent-mm 2.4 \
    --motion-um 20 --motion-hz 5 --name tissue_moving --output ~/.cache/rcabeam/spinning_ball/rf_moving.npz
uv run --no-sync python -m validation.spinning_ball score                  # Every method, every acquisition mode.
uv run --no-sync python -m validation.spinning_ball score --rf rf_moving.npz --clutter-rank 1 2 3 4 6 8   # Rank sweep.
uv run --no-sync python -m validation.spinning_ball velocity --clutter-rank 4   # Kasai against the XDoppler velocity estimator.
uv run --no-sync python -m validation.spinning_ball velocity --clutter-rank 4 --dmas --step-mm 0.1   # Also the DMAS-style prototype.
```

`score` beamforms the cached RF with each method and scores it against the true ball:

- **OPW velocity:** Kasai lag-1 axial velocity against the rigid-rotation field (bias, RMSE, correlation, slope).
- **Every method's map:** contrast against the background, overlap (Dice) of the true ball with the voxels within 6 dB of the
  core median, speckle variation, centroid error, and the difference from the same method in the reference mode
  (`ideal-15`). The methods' outputs scale differently with the echo amplitude (OPW is quadratic, DMAS linear), so each
  map is brought to an amplitude scale first, using the exponent measured by doubling the RF.
- **Velocity estimators:** `velocity` emulates the sequence of Leroy et al. (Ultrasonics 166, 2026) from the same recording, with
  RC from the even frames and CR from the odd ones (a volume period of two frames), filters each aperture on its own and compares Kasai on
  the OPW sum with the paper's XDoppler estimator (`rcabeam.velocity`), and with Kasai on every frame as a reference. The estimator also
  runs on RC-FMAS sub-volumes and, with `--dmas`, on a prototype that compresses each channel's angle-summed signal with the signed
  square root and sums over channels (a DMAS-style sub-volume that keeps the phase), with and without DMAS-CCF-ACF's real weights.
- **Clutter filter:** with tissue present the channel data are filtered with a joint SVD across frames before beamforming
  (`--clutter-rank`, two components by default). Without it the tissue, about 43 dB above the ball, hides the ball.
  Several ranks give a sweep: velocity error, the share of the ball's power kept, and the contrast and Dice of each method.

- **Model:** 80 + 80 elements at 0.11 mm pitch, rows 8.8 mm long and 0.1 mm wide (the kerf is assumed). Each plane-wave
  transmission is simulated for the row aperture transmitting and the column aperture receiving (RC), and the reverse (CR),
  at every angle and frame. Field II runs at 120 MS/s and the RF is decimated to 60 MS/s (4 x 15 MHz).
- **Cost:** Field II takes about 0.8 ms per scatterer per transmission on one core, and 30 workers give only about a 10x
  speed-up on a hybrid 8P + 16E core CPU. The default ball (40,000 scatterers, 16 angles x 2 apertures x 200 frames) is
  6,400 transmissions, roughly 3-4 hours. Static tissue is one simulation per aperture and angle; pulsating tissue is
  rigid, so it is simulated at `--states` displacements and each frame is interpolated (cubic Lagrange, 1.2% error
  against a direct simulation at an intermediate shift).
- **Checks:** elements are split into 0.4 mm sub-elements along their length; against 0.1 mm the RF differs by 5-8%
  (0.2 mm: 1.5-2%), and 0.8 mm is off by 15-25%, so 0.4 mm is a cost-driven compromise.
  With 5 angles OPW's highest sidelobe is -14.6 dB, with 16 angles -25.3 dB (XDoppler: about -25 dB with either).
- **Pulse:** the impulse response is tuned so the pulse-echo spectrum spans about 9.9-21.3 MHz at -6 dB, centred near 15 MHz.
- **Acquisition modes:** `bs100bw` is direct quadrature sampling (I and Q from consecutive RF samples), `ideal-15` and
  `ideal-30` demodulate by mixing and lowpass filtering.
- **Checked against:** a single point scatterer, which rcabeam's OPW focuses at the true position in every mode.
- **Limits:** frames are fired at once (no motion between angles), the tissue moves rigidly along z only (static, or a sinusoid), so its clutter has a low rank,
  there is no attenuation, and the ball's scatterer density is about 10 per resolution cell. The simulation parameters are in `field_ii.py` in this folder.
