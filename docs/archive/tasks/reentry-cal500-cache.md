# Cal500 cache and return diagnosis

Owner: Tahaa00. Branch: task/reentry-cal500-cache.

Capture ordered pre-tracker inputs on the Pi under the benchmark lock; preserve the shared NPZ schema. Prove Mac replay is byte-identical to the deployed integrated MOT, diagnose all GT returns, and inventory additional labeled sequences without training.

Scope: scripts/run_pipeline.py, scripts/diagnose_reentries.py, tests/test_pipeline.py, tests/test_reentry_diagnosis.py, README.md, docs/archive/STATUS.md, docs/RESULTS.md, docs/LEARNINGS.md, PRESENTATION_LOG.md and this task. External deliverables: cache_cal500, diagnosis.csv and cache_report.md in the handoff output directory.

Completed: three Pi captures and all Mac replays byte-identical; READY created; 11 diagnosed returns; extra-label inventory found no further identity GT. Full host suite: 439 passed, eight skipped. Pi lock released. Commit cannot currently write the shared Git metadata under the sandbox; no push attempted.
