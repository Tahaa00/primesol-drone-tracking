# Opt-in birth guard

Owner: Taha. Branch: task/fix-birthguard. Base: d7bdf47.

Scope: src/primesol/skytrack.py, tests/test_birth_guard.py, this task, README.md, docs/archive/STATUS.md, docs/RESULTS.md, docs/LEARNINGS.md, PRESENTATION_LOG.md, .agent/summary.md and .agent/out/ evidence.

Implement only birth_guard off/on, default off; static birth guard and short-tentative LOST-only retroactive confirmation. Score cal500, L0, L1 and FPs-only seeds 0–4, three LOVO folds and tracker latency. Reused practice data, not blind. No network, installs, training, Pi, commits or background processes.

Complete: implementation and16new tests; full suite509passed,7skipped. OFF frozen-byte identity checked on all36 cache/sequence pairs. Three threshold variants and all three LOVO folds scored. KEEP OFF; cal500 and two held-out folds regress despite more returns. .agent/summary.md and .agent/out/report.md contain evidence. No commits.
