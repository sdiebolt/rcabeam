# Field II spinning-ball phantom

A ball of random scatterers spins about an axis parallel to the probe surface. [Field II](https://field-ii.dk)
(MATLAB) simulates its RF, so the data do not come from rcabeam's own delay model. rcabeam then beamforms it, and
each method is compared with the true ball and its known velocity.

Field II is not redistributed: download it and set `FIELD_II_DIR` to its folder. MATLAB must be on `PATH`, or set
`MATLAB_BIN`. Results are cached in `~/.cache/rcabeam/spinning_ball` (`--work-dir`); rerunning with other
parameters in the same folder is refused. Run the commands below with `uv run --no-sync`.

```bash
python -m validation.spinning_ball simulate                    # The ball: 16 angles, 200 frames. Takes hours.
python -m validation.spinning_ball add-tissue                  # Optional static tissue around it.
python -m validation.spinning_ball add-tissue --density 1500 --amplitude 60 --half-extent-mm 2.4 \
    --motion-um 20 --name tissue_moving --output ~/.cache/rcabeam/spinning_ball/rf_moving.npz  # Pulsating tissue.
python -m validation.spinning_ball score                       # Every method in two acquisition modes.
python -m validation.spinning_ball score --rf rf_moving.npz --clutter-rank 1 2 3 4 6 8   # Clutter-rank sweep.
python -m validation.spinning_ball velocity --clutter-rank 4   # Kasai against XDoppler velocity.
```

## Terms

- **RC / CR:** rows transmit and columns receive, or the reverse. Every frame records both at every angle.
- **Acquisition mode** (`--modes`, `--mode`): how IQ is made from the RF. `bs100bw` is Verasonics direct sampling:
  I and Q are consecutive RF samples at 60 MS/s, so Q lags I by a quarter carrier period. Suffix `-aa` first
  bandpasses the RF like the hardware filter; `-retimed` moves Q back onto I. `ideal-15` and `ideal-30` mix and
  lowpass the RF, with simultaneous I and Q at 15 and 30 MS/s. `ideal-15` is the reference.
- **Core:** voxels within 0.7 radius of the ball center, where blurring of the edge does not matter.
- **Clutter rank:** temporal SVD components removed from the channel data before beamforming. With tissue, the
  default is 2; without filtering, the tissue (about 43 dB above the ball) hides it.

## `score` metrics

- **OPW velocity:** Kasai lag-1 axial velocity in the core against the true velocity: bias, RMSE, correlation and
  slope (estimated over true).
- **Each method's frame-averaged map:** first brought to an amplitude scale, `map ** (1 / d)`, where `d` is measured
  by doubling the RF (2 for power, 1 for amplitude). Contrast: core against the background beyond 1.6 radii.
  Dice: overlap of the true ball with the voxels within 6 dB of the core median. CV: speckle variation in the core.
  Centre: distance between the centroids of that segmentation and of the ball. Last column: relative L2 difference
  from the same method in `ideal-15`.
- Several `--work-dir` (for example different `--seed`) give mean and standard deviation. Several
  `--clutter-rank` give a sweep: velocity errors, the share of ball power kept, and contrast and Dice per method.

## Other subcommands

- **`velocity`** emulates the sequence of Leroy et al. (Ultrasonics 166, 2026): RC from even frames, CR from odd
  ones (a volume period of two frames), each filtered on its own. It compares Kasai on the OPW sum with the
  XDoppler estimator (`rcabeam.velocity`), also on RC-FMAS volumes, and splits the RMSE at the Kasai Nyquist
  velocity.
- **`add-tissue`** fills a box around the ball, not inside it. Pulsating tissue moves rigidly along z; it is
  simulated at `--states` displacements and each frame is interpolated between them (cubic, 1.2% error against a
  direct simulation).

## Model

- 80 + 80 elements at 0.11 mm pitch, 8.8 mm long and 0.1 mm wide (the kerf is assumed), split into 0.4 mm
  sub-elements (against 0.1 mm the RF differs by 5-8%).
- Field II runs at 120 MS/s; the RF is decimated to 60 MS/s. The pulse-echo spectrum spans about 9.9-21.3 MHz at
  -6 dB, centred near 15 MHz.
- The default ball is 6,400 transmissions (16 angles x 2 apertures x 200 frames) of 40,000 scatterers: several
  hours with 24 workers. Static tissue is one simulation per aperture and angle, pulsating tissue `--states` times
  that.
- Limits: all transmissions of a frame fire at once, tissue moves rigidly along z only (so its clutter has a low
  rank), there is no attenuation, and the ball has about 10 scatterers per resolution cell.
- Checks: a single point scatterer is focused at its true position in every mode. With 16 angles the highest OPW
  sidelobe is -25.3 dB (-14.6 dB with 5).
- Parameters are in `field_ii.py`.
