# Kalman and assignment audit

Owner: Almoez. Branch: `task/kalman-hungarian-audit`.

User-authorized scope: new `tests/test_kalman_hungarian.py`,
`scripts/bench_kalman_hungarian.py`, `docs/archive/KALMAN_HUNGARIAN_AUDIT.md`,
`docs/archive/kalman_hungarian_results.json`, this task, and required README,
STATUS/RESULTS/LEARNINGS/PRESENTATION_LOG records.

Tracker, stabilizer, shared interfaces and existing tests are read-only.
Audit main commit `43568e7e047edcb52e09d9352b095bf2ba4d07a8`.

Acceptance: run existing tests; verify Kalman estimates against an independent
posterior calculation and prediction invariants; check assignment integration
against exhaustive small-problem optima; measure fixed-seed synthetic tracking
with frame-rate variation, crossings, missing detections and abrupt motion.
Report errors and IDF1/ID switches with hardware, configurations and limits.
No detector, practice-video, Pi, or held-out accuracy claim without those inputs.

Outcome: complete. See docs/archive/KALMAN_HUNGARIAN_AUDIT.md. Publication base `5b23a4c`; audited component files unchanged from `43568e7`. No production implementation changes.
