# Preserve identity through close crossings

Owner: Almoez. Branch: `task/crossing-motion`. Builds on merged audit PR #22.

User-authorized implementation and retest: use reliable recent motion history
in active assignment to reduce noisy close-crossing identity swaps.

Scope: `src/primesol/skytrack.py`, new `tests/test_motion_history.py`,
`scripts/bench_crossing_motion.py`, `docs/archive/CROSSING_MOTION.md`,
`docs/archive/crossing_motion_results.json`, this task, README and required
STATUS/RESULTS/LEARNINGS/DECISIONS/PRESENTATION_LOG records.

Keep shared Track/MOT contracts, detector, camera correction and pipeline intact.
Use a soft assignment preference, retain handling of genuine turns and gaps,
and expose a zero-weight baseline for comparisons. No new dependencies.

Acceptance: new targeted regressions, existing tracker/math/stabilizer tests,
the same fixed-seed benchmark as PR #22, then previously unused synthetic seeds
after selecting the implementation. Record tradeoffs and hardware; no Pi or
real-video accuracy claims without those data.

Completed: motion-history implementation, 37 new regressions, 203 targeted passes;
780 paired cases on development and fresh seeds. Full current-base suite:
404 passed, 3 known environment/performance failures, 3 skipped. Integration
base b2b7471; source hashes and all regressions in docs/archive/CROSSING_MOTION.md.
Ready for lead review; real-video/Pi validation remains outside measured scope.
