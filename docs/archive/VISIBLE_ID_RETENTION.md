# Visible ID retention after brief detector gaps

## Decision

Keep `match_uncertainty_penalty=False` for deployment. The opt-in correction fixes
a reproduced short-gap ID swap, but seven fresh dense-crossing cases lose IDF1.
It has not been tested against the real cal500 caches or timed on the Pi.
No detector, camera, cloud, appearance, process-noise or confirmation setting changes.

Implementation began against main `1b6432f69054780c88fd2ed87c70e49e9c567392`.
Main `75ee49bfcb746bda77a3ae21d7eb0b8747edb482` was integrated before final tests,
preserving its continuity, size-gate and birth-guard options and defaults. The new
configuration field is appended, preserving all previous positional arguments.
The subsequent main `09fd93318cf3f4bffd4e11a3812c4dbdb78225f6` edge-return update
was also integrated. Its adopted edge defaults are preserved; this task does not
enable, disable or retune them in production. Synthetic cases do not exercise
image-edge returns, so equality with the older baseline is limited to this suite.

## Reproduced failure and correction

At 30 FPS, two stationary 20-pixel boxes have centres 30 pixels apart. After one
second of observations, the detector misses the second drone for six frames. On
the sixth missing frame, the first drone's detection shifts six pixels. The old
tracker assigns it the second drone's ID; both IDs remain exchanged afterwards.
Neither GT object leaves the frame. This is a constructed regression, not a
diagnosis of any particular switch in the real videos.

Mahalanobis distance alone can favor a diffuse competing track, as discussed in
[Deep SORT, section 2.3](https://arxiv.org/pdf/1703.07402). Adding a blanket recency
cascade also harmed dense crossings in the preceding investigation, so this
change retains joint active/tentative Hungarian assignment.

For each detection with at least two admissible tracks, compute the diagonal
innovation uncertainty volume `V = sqrt((Pxx + R) * (Pyy + R))`. Add
`1 - min_admissible(V) / V` to the existing position/size cost. The implementation
uses log volumes and `expm1` for numerical stability. This bounded heuristic is
not a calibrated identity probability or a complete Gaussian likelihood model.

- The penalty is between zero and one; existing physical gates remain intact.
- Unique matches, equal uncertainty volumes and invalid competitors add no cost.
- The unmatched-track cost is not increased: a row-wide increase there would
  cancel the desired penalty when only one detection is available.
- Recent tracks do not automatically win; a better-fitting uncertain track can
  still receive its own observation. Detection ordering and resolution scaling
  are covered by regression tests.
- The same costs serve deduplication proposals and the high/low assignment passes.
- Kalman updates and score thresholds remain unchanged. Confidence-based noise
  would need separate localization-error calibration; these synthetic detections
  score 0.9 and cannot establish that calibration.

## Measurements

Hardware: AMD EPYC 9V74 80-Core Processor, hosted Linux x86_64 CPU; Python 3.12.14,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1 and motmetrics 1.4.0. No Hailo or Pi used.

Development used seeds 200–201: 102 paired cases, mean IDF1 .742325 to .761748,
switches 146 to 125, eight improved and two regressing cases. No weight search or
parameter fitting followed. Fresh noise/order seeds 300–309 use 17 scenarios at
9.4/18.25/30 FPS: 510 cases, three variants, 1,530 replays / 150,690 frames. The
three variants are pinned original main, current default-off, and opt-in on.

| Fresh synthetic subset | Cases per variant | Mean IDF1 off → on | Switches off → on |
|---|---:|---:|---:|
| Existing 13 motion/crossing/control scenarios | 390 | .779804 → .780451 | 634 → 436 |
| Four constructed gap scenarios | 120 | .712637 → .788576 | 120 → 80 |
| All 17 scenarios | 510 | .764000 → .782362 | 754 → 516 |

These are equal-run means, not pooled real-video IDF1. Most of the mean IDF1 gain
comes from the constructed stationary/parallel gap cases; the existing suite's
IDF1 improvement is small. In all 510 cases, default-off emits exactly the same
MOT bytes as pinned main. On versus off improves 36 cases, worsens seven and ties
467. All seven IDF1 regressions are dense crossings; the worst is FPS18.25/seed302,
IDF1 .476658 to .339066, switches four to six. Total misses rise 23,084 to 23,152;
false-positive rows fall 16,068 to 16,055. Mean MOTA is .691677 to .691997.

The exact stationary regression at 30 FPS scores IDF1 .484127 to .939759 and two
switches to zero. It also has three extra misses while the second track confirms
again: MOTA .893939 to .886364. Avoid treating a lower switch count as sufficient
evidence of a better overall tracker.

Full per-case outputs, source hashes, MOT hashes, subgroup summaries and host
timings are in [visible_id_results.json](visible_id_results.json). Timings include
output hashing and had other host checks running during portions of the benchmark;
they are not an isolated performance comparison. End-to-end FPS, mAP and Pi latency
are not measured. The integration rerun uses the same frozen cohort to verify
compatibility, not an additional independent test set.

## Repeat synthetic checks

Validation after main integration: 36 new tests pass; the expanded tracker and
diagnostic suite passes 311 tests with one skip. Full suite: 583 passed, four
skipped and six failures. The same six fail on unchanged main09fd933: two require
missing Ultralytics, three require missing Torch, and the pre-existing cloud
timing assertion requires less than 2ms on this hosted CPU. Unchanged main passes
547 tests with four skips. No test threshold or unrelated source was changed.
All 1,530 MOT hashes match before/after integration, including opt-in outputs.

```bash
git show 1b6432f69054780c88fd2ed87c70e49e9c567392:src/primesol/skytrack.py > baseline_skytrack.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/bench_visible_ids.py \
  --baseline-source baseline_skytrack.py --seed-start 300 --seeds 10 \
  --out runs/visible-ids/synthetic.json
python -m pytest -q tests/test_visible_ids.py
```

The benchmark refuses a mismatched baseline source. All accuracy samples include
startup/confirmation; only timing excludes the first ten frames. The existing
scenarios use 20-pixel boxes, three-pixel noise (four in dense crossings), with
15% misses in the designated miss/dense cases. The new gap generator documents
its smaller jitter and fixed six-pixel disturbance; stationary/return seeds vary
detection order only. GT is evaluated after tracking and never used for matching.

## Run the required real-cache comparison

```bash
python scripts/diagnose_visible_ids.py \
  --cache-dir data/cal500-cache --videos data/practice \
  --reference-dir runs/pi-reference --edge-mode off \
  --out runs/visible-ids/cal500-comparison
```

Use the actual ordered unrounded cal500 caches and original Pi MOT references.
`--edge-mode off` reproduces the pre-edge `1b6432f` reference configuration on
both comparison arms. Omit it to preserve current main's adopted edge defaults,
using references generated with those same settings. The complete off/on
configurations are saved in the report; do not compare different edge modes.
The supplied paths are examples, not included data. The runner validates cache,
GT and video metadata; requires exact baseline/reference bytes when references
are supplied; preserves the scorer and writes results only to a new directory.

`off/`, `on/` and `comparison.json` contain six-column predictions, hashes,
per-video/pooled metrics, every switch's previous/new ID, and exact cost/gate/state
snapshots around both variants' events. It separates continuous GT annotation with
or without detector support from GT gaps. Continuous annotation does not prove
uninterrupted visibility, and a GT gap does not prove an exit. Raw detection
support is diagnostic evidence, not an oracle association. Low-score-only frames
are reported separately. Instrumented and plain replay must match byte for byte;
only plain replay contributes tracker timing. No reference means provenance is
unverified, explicitly recorded as null.

For an independent existing evaluator comparison, put
`{"match_uncertainty_penalty": true}` in an external config JSON and pass it to
`scripts/eval_idlayer.py --config ... --camera-correction off`. The live pipeline
retains current main's edge defaults; add `"edge_margin_px": 0` to both arm
configs when reproducing the historical pre-edge baseline. Before adoption, classify the actual
baseline switches, check IDF1/fragmentation/misses as well as switches on every
video and a separate capture group, and measure Pi throughput/latency. No real
cache, GT or Pi was available to this task.

Implementation: [skytrack.py](../../src/primesol/skytrack.py).
Tools: [benchmark](../../scripts/bench_visible_ids.py),
[cache comparison and diagnosis](../../scripts/diagnose_visible_ids.py).
Tests: [test_visible_ids.py](../../tests/test_visible_ids.py).
Scope: [task](tasks/visible-id-retention.md).

## Demo integration follow-up

Main `0ab60d8e302d7df017b6c5dbc37c4af2be8ea797` adds demo utilities and changes the shared presentation log. Those changes are integrated and the log conflict is resolved. Tracker, benchmark, diagnostic and regression-test source hashes are unchanged from the tested `09fd933` integration; no synthetic remeasurement was needed. On the same AMD EPYC 9V74 Linux CPU, the combined full suite gives **593 passed, four skipped, eight failures**; unchanged main gives **557 passed, four skipped, the same eight failures**. Four tests require missing Ultralytics (including two new demo tests), three require missing Torch, and one is the unchanged cloud timing budget. The 36 new tests still pass. No unrelated code or test threshold was changed.
