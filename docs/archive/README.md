# Historical archive

The CF Hackathon finished 22 Nov 2026. These records preserve experiments and
then-current decisions; they are not instructions for the final release.
See the [current README](../../README.md), [final results](../RESULTS.md) and
[current status](../STATUS.md). Original live task/status text is historical.

## Moved records

Experiment reports and raw result JSON moved from `docs/` into this directory;
research notes moved into `research/`; all task Markdown moved from `tasks/`
into `tasks/`. Historical `HANDOFF.md` and `STATUS.md` are preserved here.

- [CLOUD_EVALUATION.md](CLOUD_EVALUATION.md)
- [CLOUD_SCORING.md](CLOUD_SCORING.md)
- [CNN_COLAB_RESULTS.md](CNN_COLAB_RESULTS.md)
- [CNN_F1_PI_AB.md](CNN_F1_PI_AB.md)
- [CNN_PI_AB.md](CNN_PI_AB.md)
- [CROSSING_MOTION.md](CROSSING_MOTION.md)
- [EASY_IDENTITY.md](EASY_IDENTITY.md)
- [HANDOFF.md](HANDOFF.md)
- [KALMAN_HUNGARIAN_AUDIT.md](KALMAN_HUNGARIAN_AUDIT.md)
- [MAIN_TRACKER_VALIDATION.md](MAIN_TRACKER_VALIDATION.md)
- [ORACLE_TEST.md](ORACLE_TEST.md)
- [PI_INTEGRATED_VALIDATION.md](PI_INTEGRATED_VALIDATION.md)
- [PI_MAIN_MOTION_AB.md](PI_MAIN_MOTION_AB.md)
- [REENTRY_APPEARANCE.md](REENTRY_APPEARANCE.md)
- [RUN1_HEF_DIAGNOSIS.md](RUN1_HEF_DIAGNOSIS.md)
- [STATUS.md](STATUS.md)
- [TRACKER_FIXES.md](TRACKER_FIXES.md)
- [VISIBLE_ID_RETENTION.md](VISIBLE_ID_RETENTION.md)
- [cloud_scoring_results.json](cloud_scoring_results.json)
- [crossing_motion_results.json](crossing_motion_results.json)
- [kalman_hungarian_results.json](kalman_hungarian_results.json)
- [research/DATASETS.md](research/DATASETS.md)
- [research/PAPERS.md](research/PAPERS.md)
- [research/RESEARCH_REPORT.md](research/RESEARCH_REPORT.md)
- [tasks/_template.md](tasks/_template.md)
- [tasks/baseline-eval.md](tasks/baseline-eval.md)
- [tasks/case2-benchmark.md](tasks/case2-benchmark.md)
- [tasks/cloud-scoring.md](tasks/cloud-scoring.md)
- [tasks/cnn-filter.md](tasks/cnn-filter.md)
- [tasks/cnn-pi-ab.md](tasks/cnn-pi-ab.md)
- [tasks/crossing-motion.md](tasks/crossing-motion.md)
- [tasks/end-to-end.md](tasks/end-to-end.md)
- [tasks/fix-birthguard.md](tasks/fix-birthguard.md)
- [tasks/fix-continuity.md](tasks/fix-continuity.md)
- [tasks/fix-sizegate.md](tasks/fix-sizegate.md)
- [tasks/hailo-pi.md](tasks/hailo-pi.md)
- [tasks/kalman-hungarian-audit.md](tasks/kalman-hungarian-audit.md)
- [tasks/main-tracker-validation.md](tasks/main-tracker-validation.md)
- [tasks/motion-deployment-gate.md](tasks/motion-deployment-gate.md)
- [tasks/oracle-detector-test.md](tasks/oracle-detector-test.md)
- [tasks/p90-easy.md](tasks/p90-easy.md)
- [tasks/p90-hard.md](tasks/p90-hard.md)
- [tasks/p90-medium.md](tasks/p90-medium.md)
- [tasks/pi-final-validation.md](tasks/pi-final-validation.md)
- [tasks/pi-idlayer-bench.md](tasks/pi-idlayer-bench.md)
- [tasks/pi-main-motion-ab.md](tasks/pi-main-motion-ab.md)
- [tasks/pi-pipeline.md](tasks/pi-pipeline.md)
- [tasks/pi-runtime-fixes.md](tasks/pi-runtime-fixes.md)
- [tasks/realtime-zero-lookahead.md](tasks/realtime-zero-lookahead.md)
- [tasks/reentry-cal500-cache.md](tasks/reentry-cal500-cache.md)
- [tasks/reentry-edge.md](tasks/reentry-edge.md)
- [tasks/reentry-recovery.md](tasks/reentry-recovery.md)
- [tasks/remove-demo.md](tasks/remove-demo.md)
- [tasks/run1-fix.md](tasks/run1-fix.md)
- [tasks/run1-hailo.md](tasks/run1-hailo.md)
- [tasks/visible-id-retention.md](tasks/visible-id-retention.md)
- [visible_id_results.json](visible_id_results.json)

## Removed scripts

Each script below had no basename reference/import in `src/`, `scripts/`,
`demo_app/`, `tests/`, `notebooks/`, `configs/` or the rewritten README before
removal. No test-imported script was removed. Historical reproduction commands
may still name these scripts; they describe the original experiment.

- `scripts/bench_branchfilter.py` — one-off temporal CNN patch/CPU timing benchmark; no references in the required scan areas.
- `scripts/eval_continuity.py` — one-off continuity A/B and leave-one-video-out study; no references in the required scan areas.
- `scripts/eval_easy_identity.py` — one-off active-speed identity replay study; no references in the required scan areas.
- `scripts/eval_reentry_appearance.py` — fixed-grid cached appearance re-entry experiment; no references in the required scan areas.
- `scripts/eval_tracker_fixes.py` — one-off combined-flag study tied to a historical source revision; no references in the required scan areas.
- `scripts/loo_idlayer.py` — fixed-grid three-knob leave-one-video-out tuning experiment; no references in the required scan areas.
- `scripts/study_reentry_edge.py` — one-off edge-evidence study with hardcoded practice sequence sizes; no references in the required scan areas.

The appearance export utility was retained: being unreferenced alone does not
establish that an export tool is a one-off experiment. Production entry points,
Pi/Hailo tooling and scripts referenced by tests were retained.
