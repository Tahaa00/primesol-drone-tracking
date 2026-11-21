# Close-crossing motion history

Deployment update: motion history is now **opt-in**, with
`TrackerConfig(match_motion_weight=0.0)` as the default. The fixed actual-Pi
cal500 comparison retained the zero-weight baseline: enabling weight2 lowered
pooled IDF1 0.800330→0.778664 and hard IDF1 0.760902→0.722331, while reducing
switches 9→8. The original synthetic results below still describe explicitly
enabled weight2. The benchmark and feature tests now select that mode explicitly;
no matching formula or historical result was changed.

Date: 2026-11-21. Hardware for every result below: hosted Linux x86_64 CPU,
AMD EPYC 9V74 80-Core Processor; Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1,
pandas 3.1.1, motmetrics 1.4.0. No GPU, detector, Pi or Hailo measured here.

The change reduces noisy crossing identity swaps by retaining a reliable recent
velocity estimate alongside the Kalman state. On 30 fresh two-drone crossing
runs, MOT identity switches fell from 8 to 0 and mean IDF1 rose from 0.790441
to 0.816514. Dense four-drone cases remain difficult and individual regressions
are recorded below. This is a proposed default change for review, not a
real-video validation or deployment.

Across all thirteen scenarios with equal-run weighting, fresh-seed mean IDF1
improved from 0.759921 to 0.772216. The development-seed mean improved from
0.756102 to 0.772080. This synthetic scenario mix is not a real-world estimate.

## Behavior

- Fit velocity by least squares over the last 0.4 seconds of reliable observed
  sky positions, anchored at the latest reliable observation. Require at least
  three observations spanning 0.2 seconds. Time is in seconds, so the window
  has the same physical meaning at different frame rates.
- Mark overlapping measurements, or a measurement within another visible
  track's predicted box, as unreliable for the motion fit. Keep emitting the
  measured boxes and applying ordinary Kalman updates. A difficult crossing
  cannot immediately replace the older reliable trend in this separate fit.
- When valid assignments compete, add a bounded position-extrapolation penalty
  from this fitted speed and direction. The evaluated opt-in maximum weight is 2.0;
  stationary motion and noisy/curved fits reduce its strength. Extrapolation
  scale grows as reliable observations become older.
- Preserve the existing position/size gates, unmatched alternatives, and
  uniquely gated matches. The preference is soft so a real turn remains
  possible. Lost-track re-entry formulas and six-column MOT output are unchanged.
- Disable the extra evidence on `blind=True` camera frames and exclude those
  observations from fitting. `TrackerConfig(match_motion_weight=0)`
  restores baseline assignment behavior; exact published-result regressions
  cover all nine original scenarios at 30 FPS, seed 8.

The weights and uncertainty scale are heuristics, not calibrated identity
probabilities. Hungarian assignment and Kalman equations were not replaced;
the change supplies a more useful matching cost when measurements compete.

## Protocol and provenance

Baseline: audit commit `de15ef79b0eced37426ab32e01b95948196f48b7`, also present unchanged
in the current integration base `b2b74715c9ee866f60a1cf47aa795ee4133710c6`.
The original seeds 0–9 were used during development. Source and parameters
were frozen before evaluating fresh seeds 100–109; no tuning followed those
fresh results. Both cohorts below use the identical final source hashes.

Each cohort has 13 scenarios × 3 frame rates (9.4, 18.25, 30 FPS) × 10 seeds:
390 paired cases and 45,110 frames per variant. Together: 780 paired cases,
1,560 tracker runs, 180,440 processed frames including both variants.

Each sequence lasts six seconds. The generator supplies 20-pixel square boxes,
3-pixel Gaussian position noise per axis (none for clean_linear), and score 0.9.
Dense crossings use four drones, 4-pixel noise and 15% missing detections;
random_misses also drops 15%. Backfill and cloud are off. Camera transforms
are supplied exactly, rather than estimated. Both variants receive identical
inputs. Four added controls cover isolated right-angle turns, stop/restart,
same-direction overtaking, and a reversal at the crossing.

IDF1 and MOTA are equal-run means using motmetrics with IoU ≥ 0.5. Switches are
sums. IDF1 is not a real-world accuracy percentage. Emitted boxes retain
measurement noise, so even correct IDs need not yield IDF1 = 1. Original-ID
retention in the JSON concerns labelled emitted detections and excludes misses.

| Source | SHA-256 |
|---|---|
| Baseline skytrack.py | d92a87e8d1073a84ad4b14cf43a98e626e9227c0eabddfa539e78a33abfa88bc |
| Final skytrack.py | 9b181059a16318eb8b98bd910aa686d19f6840ef2ed0c96c9a9ffdfdae3c9677 |
| bench_crossing_motion.py | 7a67c9f9853e962d3264b255187a6f33d9adcd960171b0c0a313b195f8ce660f |
| bench_kalman_hungarian.py | fae1f8679a4d7db52069eb8ea236cd8aecc152ec03370a0e32aa695999bb2319 |

Raw paired cases, timing, versions and tests:
[crossing_motion_results.json](crossing_motion_results.json).

## Original development seeds 0–9

| Scenario (30 runs each) | IDF1 before → after | MOTA before → after | ID switches before → after | IDF1 better / worse runs |
|---|---:|---:|---:|---:|
| clean_linear | 0.991191 → 0.991191 | 0.982536 → 0.982536 | 0 → 0 | 0 / 0 |
| noisy_linear | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| crossing | 0.756591 → 0.810033 | 0.648871 → 0.651299 | 16 → 4 | 5 / 0 |
| random_misses | 0.735652 → 0.735777 | 0.528431 → 0.528616 | 0 → 0 | 1 / 0 |
| one_second_gap | 0.783406 → 0.783406 | 0.590751 → 0.590751 | 0 → 0 | 0 / 0 |
| abrupt_turn | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| exact_camera_pan | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| clutter | 0.817125 → 0.826059 | 0.654942 → 0.659083 | 42 → 3 | 2 / 0 |
| dense_crossing | 0.326214 → 0.386340 | 0.166072 → 0.177260 | 612 → 449 | 17 / 8 |
| right_angle_turn | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| same_direction_overtake | 0.684832 → 0.729166 | 0.646649 → 0.648231 | 32 → 20 | 7 / 3 |
| stop_restart | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| crossing_turn | 0.613357 → 0.654121 | 0.645648 → 0.647003 | 32 → 26 | 4 / 3 |

The reproduced 30 FPS, seed 8 crossing improved from
IDF1 0.414566 to 0.815126,
2 to 0 switches,
with both original IDs retained for every labelled emitted detection afterward.

## Fresh seeds 100–109

| Scenario (30 runs each) | IDF1 before → after | MOTA before → after | ID switches before → after | IDF1 better / worse runs |
|---|---:|---:|---:|---:|
| clean_linear | 0.991191 → 0.991191 | 0.982536 → 0.982536 | 0 → 0 | 0 / 0 |
| noisy_linear | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| crossing | 0.790441 → 0.816514 | 0.634576 → 0.636233 | 8 → 0 | 3 / 0 |
| random_misses | 0.732162 → 0.732162 | 0.520485 → 0.520485 | 0 → 0 | 0 / 0 |
| one_second_gap | 0.774192 → 0.774192 | 0.573342 → 0.573342 | 0 → 0 | 0 / 0 |
| abrupt_turn | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| exact_camera_pan | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| clutter | 0.814533 → 0.816400 | 0.633919 → 0.635956 | 22 → 0 | 1 / 0 |
| dense_crossing | 0.326584 → 0.374619 | 0.162263 → 0.168267 | 533 → 432 | 21 / 8 |
| right_angle_turn | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| same_direction_overtake | 0.706104 → 0.751203 | 0.631155 → 0.632249 | 28 → 20 | 6 / 2 |
| stop_restart | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| crossing_turn | 0.661202 → 0.699960 | 0.630461 → 0.631534 | 24 → 18 | 3 / 0 |

All fresh two-drone crossing runs kept their two original IDs. All 30 dense
runs still contain identity switches. Dense IDF1 worsened in 8/30 runs and
same-direction overtaking worsened in 2/30, despite improved scenario means.
For example, overtaking at 18.25 FPS, seed 104 dropped from IDF1 0.784404
to 0.458716. In the development cohort, dense/overtaking/crossing-turn IDF1
worsened in 8/3/3 runs respectively. These are substantive limits, not
rounding noise.

Clean motion, separated noisy motion, isolated turns/stops, one-second gaps,
and exact camera pans retain their fresh-seed baseline IDF1. These controls
do not establish robustness to real detector merges, long occlusions,
unknown camera motion, or similar-looking drones changing direction together.

## Runtime cost

Only `tracker.step` is timed; first ten frames are excluded. Run order
alternates by seed. Values are equal-run means on the CPU named above;
the p95 column averages per-run p95 values and is not a pooled percentile.

| Fresh-seed scenario | Mean step ms, before → after | Mean of per-run p95 ms, before → after |
|---|---:|---:|
| crossing | 0.472 → 0.603 | 0.608 → 0.853 |
| dense_crossing | 0.660 → 1.064 | 0.863 → 1.446 |
| same_direction_overtake | 0.473 → 0.666 | 0.619 → 0.933 |

No end-to-end FPS or Pi overhead is inferred from these measurements.

## Tests and reproduction

Targeted tracker/math/stabilizer suite: **203 passed**, including 37 new motion
tests. Full current-base suite: **404 passed, 3 failed, 3 skipped**. Two failures
require absent Ultralytics; the existing cloud performance test measured
3.965 ms against its <2 ms threshold on this CPU. The same failure classes
occurred before this change. Three Torch-dependent tests were skipped.
The full suite is therefore not green on this host.

Run from a normal checkout containing the baseline commit:

```bash
python scripts/bench_crossing_motion.py --seed-start 0 --out runs/crossing-development.json
python scripts/bench_crossing_motion.py --seed-start 100 --out runs/crossing-fresh.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_motion_history.py tests/test_kalman_hungarian.py tests/test_skytrack.py tests/test_stabilize.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

The benchmark loads the baseline using `git show` and verifies its source
hash; `--baseline-source` optionally accepts that same verified file.
No new dependency or borrowed implementation was added.

Real cached detections/practice-video A/B and Pi latency are the next
validation gate before adopting the proposed default. The fresh seeds are
new noise draws on the same motion generators, not unseen real trajectories.
