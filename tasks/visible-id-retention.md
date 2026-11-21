# Task: visible ID retention

Owner: Almoez · Branch: `task/visible-id-retention`

## Goal
Prevent uncertain tracks from taking another visible drone's observations after a
brief detector gap. Preserve joint assignment, existing physical gates and measured
deployment settings. Supply a real-cache comparison and switch-diagnosis runner.

## Files you may touch
- `src/primesol/skytrack.py`
- `scripts/bench_visible_ids.py`, `scripts/diagnose_visible_ids.py`
- `tests/test_visible_ids.py`
- `docs/VISIBLE_ID_RETENTION.md`, `docs/visible_id_results.json`
- `tasks/visible-id-retention.md`
- Required `README.md`, `docs/STATUS.md`, `docs/RESULTS.md`, `docs/LEARNINGS.md`,
  `docs/DECISIONS.md`, `PRESENTATION_LOG.md` records.

## Interfaces to respect
Six-column measured-box output, high/low detection handling, joint active/tentative
matching, re-entry contracts and all existing deployment defaults. No model,
dataset, library, pipeline or shared `types.py` changes.

## Acceptance check
- Reproduce the six-frame dropout ID swap with the frozen baseline; prevent it
  with the proposed mode, including detection-order and moving-object controls.
- Compare fixed synthetic crossing, clutter, turn and overtaking cases against
  pinned main, including fresh seeds and per-case regressions; do not hide losses.
- Run focused and full tests before pushing; separate pre-existing/environment
  failures and hosted CPU timing from actual Pi claims.
- Keep deployment opt-in until paired real cal500 replay and Pi timing pass.

## Report
Record hardware, source/protocol hashes, accuracy, failure cases and timing limits
in `docs/VISIBLE_ID_RETENTION.md` and required shared logs. Real input files remain
outside GitHub; the reproducible runner must fail on incompatible cache/GT input.

## Completion
Integrated main09fd933 and preserved its continuity/size/birth controls and adopted edge defaults.
36 new tests and 311 expanded focused tests pass (one focused skip). Full hosted
suite: 583 passed, four skipped; six failures reproduce on unchanged main (547
passed): missing Torch/Ultralytics plus the existing cloud timing budget.
Fresh510 cases improve mean IDF1 .764000 to .782362, switches754 to516; seven dense
regressions remain. All1530 prediction hashes match before/after main integration.
Default-off stays byte-identical to original main. Real cal500 inputs and Pi
timing unavailable; pushed implementation remains opt-in for lead review.
