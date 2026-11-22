# Kalman and assignment accuracy audit

2026-11-21 15:28 Europe/Berlin. Hardware: AMD EPYC 9V74 80-Core Processor, Linux x86_64 CPU, Python 3.12.14.
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, motmetrics 1.4.0;
pytest 9.2.0 and OpenCV headless 5.1.0.95.

Audited `main` commit `43568e7e047edcb52e09d9352b095bf2ba4d07a8`; carried forward onto
`5b23a4c62822eccccabb9c98318a64d69555c910`, whose tracker, shared types, stabilizer and
MOT scorer are identical. Existing implementation/defaults were not changed.

## Findings

The Kalman numerical checks and assignment integration checks pass. Identity
quality is strongly scenario-dependent: separated motion and detection gaps
retain IDs, while noisy crossings and clutter expose incorrect associations.
There is no single meaningful "Kalman/Hungarian accuracy percentage" independent
of motion, detection noise, and the matching cost.

The active filter is a four-state constant-velocity model [x,y,vx,vy], with
continuous white-acceleration process covariance and a Joseph-form update.
Lost-track means use exponentially decaying velocity. Frame matching uses
predicted position uncertainty and box-size ratios; re-entry also uses speed,
direction and optional terms. The assignment solver selects an optimal cost
assignment, which can still represent the wrong physical identity.

The source calls SciPy `linear_sum_assignment`. Its documented implementation
is modified Jonker-Volgenant, commonly referred to as Hungarian matching in
tracking discussions: [SciPy primary documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

## Tests actually executed

- Existing SkyTracker/stabilizer suite: **102 passed**.
- New `tests/test_kalman_hungarian.py`: **64 passed**.
- Combined targeted run including two newly merged compiler tests: **168 passed**.
- Final complete suite: **353 passed, 3 failed, 3 skipped**. Two failures are
  missing Ultralytics in this environment; the existing cloud speed assertion
  measured 4.050 ms against its 2 ms threshold on this CPU. The three skipped
  CNN tests require Torch. These failures also occurred before the new tests
  and are outside Kalman/assignment correctness; this is not a clean full-suite result.

New checks cover 20 randomized posterior updates against an independent
information-form calculation; active-state prediction/covariance invariance
across time partitions; analytic lost-velocity decay; blind-frame uncertainty;
2,000 steps of covariance stability; exact size/position gates; and a geometric
case where greedy nearest-neighbour matching is suboptimal.

The returned assignments agree with exhaustive enumeration in **100 nonempty
small problems**: 80 frame-assignment and 20 re-entry cases. Another 40
empty-side cases verify unmatched bookkeeping. This validates cost optimality
and mapping, rather than proving identity correctness on footage.

## Synthetic protocol

Reproducer: [scripts/bench_kalman_hungarian.py](../../scripts/bench_kalman_hungarian.py).
All per-run results: [kalman_hungarian_results.json](kalman_hungarian_results.json).

- 270 full-tracker sequences: 9 scenarios x 3 frame rates x 10 seeds,
  **31,230 frames** total; each sequence is six seconds.
- FPS: 9.4, 18.25, 30; seeds 0 through 9. Boxes are 20 x 20 pixels.
- Default `TrackerConfig`, backfill off, cloud off. Supplied camera transforms
  are exact; CameraMotion estimation is not evaluated.
- Clean motion has no noise. Other scenarios have independent 3 px standard
  deviation per axis. Dense crossing uses 4 px noise and 15% random misses.
- Two drones in ordinary scenarios; four close, overlapping trajectories in
  dense crossing. Random-miss scenario drops 15% of detections; gap scenario
  hides one drone's detections for one second. GT remains present during misses.
- Clutter adds Poisson(0.3) high-confidence false boxes per frame at random image
  positions. All detections score 0.9; confidence calibration is not simulated.
- MOT metrics use IoU >= 0.5; summary values are equal-weight means over runs.
  Initial-ID retention is the fraction of labelled emitted detections that
  keep the first ID assigned to their true drone. It excludes misses and false
  boxes, so read it together with IDF1 and MOTA.

## Default tracker results

| Scenario | Mean IDF1 | Mean MOTA | Initial-ID retention | Runs with ID switches | Total switches |
|---|---:|---:|---:|---:|---:|
| clean_linear | 0.991 | 0.983 | 100.0% | 0/30 | 0 |
| noisy_linear | 0.824 | 0.651 | 100.0% | 0/30 | 0 |
| crossing | 0.757 | 0.649 | 91.5% | 7/30 | 16 |
| random_misses | 0.736 | 0.528 | 100.0% | 0/30 | 0 |
| one_second_gap | 0.783 | 0.591 | 100.0% | 0/30 | 0 |
| abrupt_turn | 0.824 | 0.651 | 100.0% | 0/30 | 0 |
| exact_camera_pan | 0.824 | 0.651 | 100.0% | 0/30 | 0 |
| clutter | 0.817 | 0.655 | 98.7% | 3/30 | 42 |
| dense_crossing | 0.326 | 0.166 | 49.5% | 30/30 | 612 |

Clean IDF1 is below 1 because the default confirmation delay suppresses initial
observations. Noisy separated motion retains its identities but has lower IDF1:
20-pixel boxes with 3-pixel jitter sometimes miss the IoU threshold. Reported MOT
boxes are the measured detections, not smoothed Kalman-state boxes.

Noisy two-drone crossings have switches in 7/30 runs. Dense four-drone crossings
have switches in 30/30. Dense geometry is deliberately ambiguous and includes
noise/misses; this is a stress test, not evidence that all real footage performs
this poorly. No appearance features are supplied.

Three worst-IDF1 cases were rerun and reproduced every reported metric/count:

| Scenario | FPS | Seed | IDF1 | Switches |
|---|---:|---:|---:|---:|
| crossing | 30 | 8 | 0.414566 | 2 |
| clutter | 30 | 4 | 0.686275 | 32 |
| dense_crossing | 18.25 | 5 | 0.211854 | 26 |

MOT switch counts and labelled-detection retention are different measurements:
when boxes overlap, the evaluator can also reassign spatial correspondences.

## Kalman position error with known associations

These 120 trials isolate the filter: four motions x three FPS x ten seeds.
Each observes six seconds of 20-pixel boxes with 3 px Gaussian noise per axis;
the first second is excluded from error measurements. Association is supplied
correctly. Errors are Euclidean-position RMSE; the table averages run RMSEs.
Prediction error is measured before the current observation, filtered error
after it, so these measure different information availability.

| Motion | Raw detection RMSE (px) | Next-frame prediction RMSE (px) | Filtered-state RMSE (px) |
|---|---:|---:|---:|
| constant_velocity | 4.158 | 7.190 | 3.703 |
| acceleration | 4.158 | 7.160 | 3.701 |
| abrupt_turn | 4.158 | 7.329 | 3.706 |
| weave | 4.158 | 7.228 | 3.702 |

Constant-velocity filtering reduces mean error from 4.158 to 3.703 px, about
10.9%. Its one-frame prediction error is 7.190 px. By FPS:

| FPS | Raw RMSE (px) | Prediction RMSE (px) | Filtered RMSE (px) |
|---|---:|---:|---:|
| 9.4 | 4.116 | 9.306 | 3.973 |
| 18.25 | 4.159 | 6.898 | 3.715 |
| 30.0 | 4.199 | 5.366 | 3.422 |

These filtered-state improvements do not directly change exported box accuracy:
the tracker emits observed boxes. The filter mainly supports identity matching.

## Exploratory process-noise sensitivity

An additional 480 oracle-association trials compare process-noise settings
6, 12, 24 (current default), and 48 across the same four motions/FPS/seeds.
Constant-velocity results:

| Process-noise setting | Prediction RMSE (px) | Filtered RMSE (px) |
|---|---:|---:|
| 6 | 4.523 | 3.098 |
| 12 | 5.715 | 3.422 |
| 24 | 7.190 | 3.703 |
| 48 | 8.706 | 3.914 |

Lower process noise helps these constructed trajectories. This is an exploratory
sensitivity result with correct associations, not a validated replacement
setting or evidence of improved real-video IDF1. Defaults remain unchanged.

## Reproduce

Use the project's dependencies plus pytest; the recorded numerical versions
above are the environment used for this report.

```bash
python -m pytest -q tests/test_kalman_hungarian.py tests/test_skytrack.py tests/test_stabilize.py
python scripts/bench_kalman_hungarian.py --out runs/kalman_hungarian.json --noise-sweep
```

## Recommended next work and limits

1. Replay real cached detections with GT, emphasizing close passes and clutter,
   and measure IDF1/ID switches per video.
2. Evaluate process/measurement noise and association-cost changes together on
   separate validation clips; retain a held-out check before selecting defaults.
3. Review a crossing failure frame by frame to distinguish noisy prediction,
   deduplication, gating and identity ambiguity before changing the solver.

This session had no practice videos, detector checkpoints, GPU or Pi access.
No real-video accuracy, mAP@50, end-to-end FPS, or hardware throughput was measured.
The new benchmark and tests add evidence; they do not alter tracking behavior.
