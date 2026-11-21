# Cloud scoring fix and incremental-value check

2026-11-21. This task fixes the optional cloud adapter and tests whether it
adds recovery value. The cloud remains disabled by default. Real practice
caches and ground truth are on the user's PC and were unavailable in this
session; the included local replay command is required before a real-video
adoption claim.

The integration base is main `b136dad18bca65feca7482c1b4630cc5e9bcf6df`.
That revision keeps motion history opt-in after the actual Pi comparison
reported in [PI_MAIN_MOTION_AB.md](PI_MAIN_MOTION_AB.md). This task preserves
that deployment decision, particle dynamics, all tracker formulas and gates,
camera handling, detector/pipeline code, and six-column output.

## What changed

Previously the cloud added `-log(P(old ID))` to each reuse cost while the
new-ID alternative received no corresponding probability cost. A cloud
probability below 1e-6 also imposed an infinite rejection.

The adapter now supplies:

```text
cloud adjustment = clip(log(P(new)) - log(P(old)), -1, +1)
```

This is evidence relative to a new identity. Equal old/new support contributes
zero; old-ID support can reduce the reuse cost; new-ID support can increase it.
The tracker still owns birth costs, its reuse margin and physical feasibility.
The cloud cannot reopen a failed physical gate. Missing optional cloud state
contributes zero. Zero probabilities are numerically floored, never converted
to an identity veto.

The adapter's `new_cost` now returns zero in this relative convention; the new
probability is already included in `cost`. Standalone cloud probabilities and
`PossibilityCloud.cost_matrix` retain their existing meaning. The evaluator's
decision CSV now logs the signed adjustment actually applied.

The budget defaults to one cost unit and is configurable through the adapter's
keyword-only `max_adjustment`. The existing offline experiment weight scales
that bounded value, so its final magnitude is at most weight × budget.
Weight zero reproduces baseline output. Neither the budget nor particle
parameters were fitted to the evaluated sequences.

This repairs an integration bias; it does not calibrate the cloud model.
Clipping can also flatten differences between strongly supported old-ID
hypotheses. The benchmark evaluates this conservative setting, not every
possible cloud cost calibration.

## Reproduced failure and regression coverage

In the isolated tracker-confirmation regression, the baseline reuse cost is
2.223601 and the reuse threshold is 2.6. With mocked equal probabilities
P(old)=P(new)=0.5, the old adapter raises that cost to 2.916748 and creates a
new ID. The corrected adapter leaves 2.223601 unchanged and preserves the ID.
This is a mechanism test with controlled probabilities, not an accuracy result.

Regressions also cover finite tiny-probability costs, missing-state fallback,
physical gates, evidence favoring either hypothesis, invalid/zero budgets,
zero-weight prediction equivalence, signed decision logs, GT-defined return
denominators, and a file-based NPZ/GT replay matching the same in-memory inputs.

The benchmark's legacy cost policy was checked against the frozen original
adapter on all ten initial scenarios: identical prediction hashes and metrics.
Original adapter SHA-256:
`f47851c3184e3cb878663e0a7cdbef648c11e3334c1815118467ee6546945f41`.

## Paired comparison

Hardware: hosted Linux x86_64 CPU, AMD EPYC 9V74 80-Core Processor,
Python 3.12.14. Exact NumPy/SciPy/pandas/motmetrics versions and source hashes
are in [cloud_scoring_results.json](cloud_scoring_results.json).
No detector inference, training, GPU or Pi timing is measured here.

| Variant | Evidence added to the unchanged tracker |
|---|---|
| off | None: validated tracker configuration |
| legacy | Original one-sided penalty and infinite probability veto |
| balanced_motion | Corrected adapter; particle dynamics enabled, negative observations disabled |
| balanced_full | Corrected adapter and original negative observations |
| kalman_gaussian | Simpler experimental control using the existing lost Kalman mean/covariance, the same width kernel/uniform new prior, and the same bounded relative score; no particles or negative observations |

The Gaussian control is an alternative simpler model, not an exact
approximation with identical particle dynamics. It is confined to the
benchmark and is not a deployment feature.

Each main cohort contains 12 scenarios × 3 frame rates (9.4, 18.25, 30 FPS) ×
5 noise seeds: 180 paired cases. Development seeds are 0–4; fresh seeds are
100–104. A separate interaction check repeats the fresh cases with explicit
motion-history weight 2, comparing off, balanced_motion and balanced_full.
All other tracker settings stay fixed, including the deployment weight 0 for
the primary cohorts. Particle RNG seed is 0, matching the runtime default.

Sequences last eight seconds and use 20-pixel boxes, 3-pixel Gaussian
measurement noise per axis, score 0.9 and 5% random missing detections
(no random misses in the no-loss control). One new target uses a 26-pixel box.
Scenarios cover ordinary motion, straight/turning/reversing hidden paths,
two simultaneous returns, leaving an image edge, an exact camera pan away
and back, unreliable-camera frames, a detection burst, hidden crossings,
and new targets near an old path or before the real target returns.

All variants see identical detections, transforms, GT and return events.
Truth is consulted only after tracking. The intentionally similar new target
can be ambiguous without appearance evidence; no motion-only method is
guaranteed to distinguish it.

IDF1 is reported both as an equal-run mean and pooled from identity counts;
these are different aggregations. Return events come from GT gaps of at least
0.4 seconds, using one second before exit and one second after return.
This differs from the older Case 2 script's fixed 15-frame default.
One-to-one IoU >=0.5 matching determines observed identities. Missing IDs or
missed returns remain in the denominator.

Wrong reuse counts cover all confirmation decisions with known GT, including
false reuse by a new drone and short detection gaps. They are not the
complement of the GT-defined same-ID-return count. Unknown reuse decisions
are reported separately.

Timing includes tracker.step and the PD-map setter, excluding input generation,
map conversion, scoring, output serialization/I/O and initialization. The first
ten frames are excluded. Variant order rotates across cases. Mean timing is
an equal-run average; the p95 summary averages per-run p95s. Hosted CPU
measurements are not end-to-end FPS or evidence of Pi latency.

## Measured results and decision

Keep the cloud **off** for the current build. The scoring fix substantially
improves the old cloud, but the corrected full cloud still loses to the
validated baseline. The simpler Gaussian control adds no value either.

These measurements cover 360 distinct synthetic sequences, 2,340 tracker
replays and 360,360 processed frames. The interaction experiment reuses the
fresh sequences; it is not another independent dataset. Source hashes are
identical across all three cohorts and match the published implementation.

### Development seeds 0–4, motion history weight 0

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7684 | 0.7704 | 0.6010 | 27 | 157/180 | 45 | 0.437 | 0.663 |
| legacy | 0.7302 | 0.7375 | 0.5993 | 89 | 95/180 | 38 | 0.699 | 1.105 |
| balanced_motion | 0.7553 | 0.7618 | 0.6004 | 43 | 141/180 | 67 | 0.620 | 1.007 |
| balanced_full | 0.7648 | 0.7686 | 0.6008 | 31 | 153/180 | 50 | 0.615 | 1.006 |
| kalman_gaussian | 0.7684 | 0.7704 | 0.6010 | 27 | 157/180 | 45 | 0.440 | 0.684 |

### Fresh seeds 100–104, motion history weight 0

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.417 | 0.644 |
| legacy | 0.7339 | 0.7385 | 0.6016 | 81 | 100/180 | 56 | 0.664 | 1.066 |
| balanced_motion | 0.7607 | 0.7636 | 0.6028 | 37 | 143/180 | 65 | 0.582 | 0.949 |
| balanced_full | 0.7683 | 0.7696 | 0.6032 | 27 | 153/180 | 48 | 0.588 | 0.974 |
| kalman_gaussian | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.421 | 0.637 |

On fresh inputs the corrected full cloud has eight fewer successful returns,
11 more wrong reuse decisions and 40.9% more mean tracker time than off.
Its predictions are byte-identical to off in 176/180 cases. The remaining
four cases all reduce IDF1; none improve it. All four are hidden crossings
(9.4 FPS seed 104; 18.25 FPS seeds 101, 102 and 103). Hidden-cross returns
fall from 28/30 to 20/30. Development similarly has two regressions and zero
improvements, with 178/180 identical predictions.

The Gaussian control is byte-identical to off in all 360 development/fresh
cases. Full-cloud negative observations do affect decisions: compared with
motion-only particles on fresh cases, they raise same-ID returns from 143 to
153 and reduce wrong reuses from 65 to 48. That additional information still
does not outperform off. All variants fail the distractor-before-return
scenario (0/15 same-ID returns per cohort), so the baseline also has limits.

### Fresh seeds repeated with motion history weight 2

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.484 | 0.721 |
| balanced_motion | 0.7607 | 0.7636 | 0.6028 | 37 | 143/180 | 65 | 0.653 | 1.024 |
| balanced_full | 0.7683 | 0.7696 | 0.6032 | 27 | 153/180 | 48 | 0.657 | 1.014 |

All 540 prediction hashes match the corresponding motion-weight-0 run.
This recovery-focused suite therefore finds no interaction with the opt-in
active-motion term. It does not contradict separate active-crossing tests or
the actual Pi evidence that selected motion weight 0 for deployment.

An initial ten-scenario pilot had no corrected-cloud regressions. We added
two harder scenarios (hidden crossing and an early distractor) before the
final development/fresh runs. No scoring budget or particle parameters were
changed. The initial pilot is not pooled into the results above. Fresh seeds
are new noise draws for the same designed scenarios, not independent real
footage or a guarantee of generalization.

### Verification

On the named hosted CPU, **131 focused tests passed**. The complete suite on
integrated main `b136dad18bca65feca7482c1b4630cc5e9bcf6df` plus this change
finished with **451 passed, six failed and three skipped** in 12.66 seconds.
Two failures require unavailable Ultralytics; three require unavailable Torch.
The sixth is the existing cloud timing guard: 4.023 ms for ten 256-particle
clouds and ten candidates against its 2 ms limit. That timing test also failed
before the scoring change. Skips are Torch-dependent. No failure is hidden
or converted into a pass. The change adds 22 test cases.

End-to-end FPS, detector mAP, real-video accuracy and Pi timing were not
measured for this change. The real-cache replay path was exercised with a
file-based synthetic fixture and matched in-memory outputs and scores.


## Run the real-input comparison locally

No source videos or new detector inference are required when detection caches
already exist. Use a checkout containing this change and the project's Python
dependencies. Put detection caches in one directory and matching labels in
one of these layouts:

```text
cache/easy.npz         labels/easy.txt
cache/medium.npz       labels/medium/gt.txt
cache/hard.npz         labels/hard/gt/gt.txt
```

Each cache must follow the existing `load_cache` contract; GT may use six or
nine MOT columns. Verify that the caches, label frames and detector checkpoint
belong together. Matching dimensions/FPS alone cannot establish video lineage.

```bash
python scripts/bench_cloud_recovery.py --cache-dir "path/to/cache" --gt-root "path/to/labels" --motion-weight 0 2 --out runs/cloud-real
```

This uses camera correction off for every variant. If cached camera correction
is also relevant, repeat into a new output directory with `--camera cached`.
Optional aligned texture maps can be supplied with `--pd-dir`; they affect
legacy/full cloud variants only. The motion-only and Gaussian controls remain
free of negative observations.

The output directory contains `summary.md`, `results.json` and six-column
predictions per setting. The JSON records cache and GT hashes, all per-case
scores, return details, wrong reuses and timing. A fresh output directory is
required to avoid replacing earlier results.

Synthetic reproduction:

```bash
python scripts/bench_cloud_recovery.py --out runs/cloud-development
python scripts/bench_cloud_recovery.py --seed-start 100 --out runs/cloud-fresh
python scripts/bench_cloud_recovery.py --seed-start 100 --motion-weight 2 --variants off balanced_motion balanced_full --out runs/cloud-motion2
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

The cloud has mechanisms the Kalman baseline lacks: multiple motion hypotheses
and visibility-dependent negative observations. Therefore a negative ablation
does not prove the feature is mathematically redundant for every deployment.
It can establish that this implementation has not earned its extra complexity
on the measured inputs. Real cached replays and a separate Pi timing check
remain necessary before enabling it.
