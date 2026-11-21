# Actual Pi check of the main-tracker motion preference

2026-11-21. **The current default motion weight 2 does not pass the stable-ID
adoption gate for this fixed Pi detector setup.** Pooled IDF1 falls
0.800330→0.778664 and hard-video IDF1 falls 0.760902→0.722331. Switches improve
9→8 and MOTA 0.749374→0.749652; those tradeoffs are retained, not hidden.

This report validates a tracker-only substitution in the frozen hardware
pipeline. It is not a full-current-main pipeline or runtime-cleanup validation.
The separate832px cached check is in [MAIN_TRACKER_VALIDATION.md](MAIN_TRACKER_VALIDATION.md);
its scores are not transferred to this actual HEF experiment.

## Isolation and provenance

A new Pi stage copies the previously validated pipeline. Its Python-source
manifest differs from the original stage in exactly one file:
`src/primesol/skytrack.py`, taken from main commit f952e77. The same pipeline,
Hailo adapter, decoder, tracker inputs, model and controls otherwise remain.
The original stage is not modified; its entire Python-source manifest is
asserted identical before and after every run so future F1 pairing stays causal.

- Original tracker SHA256:
  `d92a87e8d1073a84ad4b14cf43a98e626e9227c0eabddfa539e78a33abfa88bc`.
- Main f952e77 tracker SHA256:
  `9b181059a16318eb8b98bd910aa686d19f6840ef2ed0c96c9a9ffdfdae3c9677`.
- Unchanged staged pipeline SHA256:
  `bd4d71440178631bd859dad1ce085f1a2ba23fa559d11f2e7c5222938b9c5fef`.
- Same corrected 500-entry HEF SHA256:
  `91c091216b53c1a2ec0e67002b5db37e4f8e9ffc7039513c1decc70b192d426c`.

Hardware: actual Raspberry Pi 5 + Hailo-8, installed HailoRT 4.23, Python 3.13.5,
OpenCV 4.10.0/NumPy 2.2.4/SciPy 1.18.1. OpenCV four threads, OpenBLAS one.
Camera correction, CNN, cloud and rendering are off. Original OpenCV decoding,
ordered async 4, HEF NMS/host confidence 0.05 and source dimensions remain fixed.
All source videos match the original practice files by SHA256 and size. No
interim B960 checkpoint, training or new runtime installation is used.

The experiment wrapper constructs the new tracker with fixed
`match_motion_weight=0` or the existing default 2. Both complete dataclass configs
are saved and asserted to differ only in that field. All three clips run under
each fixed setting: easy 511, medium 713, hard 1375 decoded frames. No model,
threshold, physical parameter or per-video setting is selected from this test.
GT is read only afterwards by the independent score-only evaluator.

## Actual tracking results

`scripts/baseline_eval.py --score-dir` independently scores the old 500-off
reference, new motion0 and new motion2 at IoU 0.5.

- Old reference and new motion0 are **byte-identical on every clip**:
  pooled IDF1 **0.800330**, MOTA **0.749374**, **9 switches**,12 predicted IDs.
  Easy/medium/hard IDF1 **0.903306 /0.797732 /0.760902**.
- New default motion2 keeps easy and medium MOT **byte-identical** to motion0.
  Hard MOT differs, with 2078 rather than 2076 rows.
- Motion2 pooled IDF1 **0.778664**, MOTA **0.749652**, **8 switches**,
 12 predicted IDs. Hard IDF1 **0.722331**, MOTA **0.613161**,4 switches,
  compared with motion0's **0.760902 /0.612662 /5**.
- Pooled misses 405→404 and false positives 487→488. The small detection/MOTA and
  switch-count improvements do not establish better global identity continuity.

The hard-video result is the only changed sequence in this comparison. The
experiment does not establish the cause of each changed identity assignment;
that would need a separate decision trace. The three clips are reused practice
evaluation, not independent generalization evidence. Do not claim that motion
history is universally harmful from this result.

## Actual runtime and verification

Complete actual Hailo inference and tracking, no cached detections or rendering:

- Motion0 easy/medium/hard: **83.08 /83.06 /73.48 FPS**;
  frame-read→ordered-write p95 **49.14 /49.18 /78.12ms**.
- Motion2 easy/medium/hard: **82.13 /83.04 /73.79 FPS**;
  p95 **50.70 /49.65 /77.44ms**.

All six runs process every 511/713/1375 source frame, with valid six-column finite,
positive, in-bounds boxes, integer frame/ID and no duplicate frame-ID. The
score-only evaluator's 2595 GT/prediction extent frames do not indicate skipped
source frames; each variant decodes 2599. Initial model setup is outside the
pipeline timer. Ordered queue latency is included; overlapping stage times are
not additive. Sequential finite runs are not a paired cold-start speed study.
Board temperature rises 49.9°C→75.7°C;
sampled flags remain 0xe0000 with current low bits clear. No sustained or mAP@50
claim is made. The shared Pi lock is released after completion.

External `main_motion_results` contains `hardware_validation.json` with source
manifests/full configs/input hashes, `validation.json` with exact MOT hashes,
`paired_metrics.json`, canonical predictions and summaries under `motion0` and
`motion2`, and independently generated `scored_old500`/`scored_motion0`/
`scored_motion2` reports. Exact machine locations are in the shared handoff log;
no model binaries, videos or raw prediction data are committed.

## Deployment implication

Keep the known validated motion0 setting for this current Pi path; leave2
available as an opt-in experiment. Root owns a separate minimal default-only
change rather than altering tracker logic here. No practice threshold tuning
or per-video routing is warranted. The original 500/CNN-off backup and original
F1 source stage are retained. A final smoke with the reviewed runtime cleanup
and current-main integration is still a separate requirement.

Documentation-branch verification on Darwin arm64 CPU:404 tests passed,6 skipped, one existing pandas warning. No source or default changes in this report.

After reconciling main3106254 CNN export/report records:411 host tests passed,6 skipped on Darwin arm64 CPU. Runtime, trainer, tests and model artifacts exactly match that upstream main; this branch differs only in documentation. Neither the test merge nor this report changes the frozen Pi source provenance.
