# Oracle detector ceiling

Owner: Tahaa00. Branch: task/oracle-detector-test. Base: 1b6432f.

Reproduce deployed cal500 pooled IDF1 0.800, nine switches, twelve IDs and four of eleven returns before proceeding. Use GT boxes without IDs in the cache contract, preserve metadata, and replay unchanged deployment defaults. L0 plus five seeds each for L1/L2/L3/misses-only/FPs-only; diagnose switches and returns for L0 and L1 seed zero. Reused practice data, not blind.

Scope: scripts/oracle_detections.py, scripts/eval_oracle.py, tests/test_oracle_detections.py, docs/archive/ORACLE_TEST.md, .agent/codex-report.md, README.md, docs/archive/STATUS.md, docs/RESULTS.md, docs/LEARNINGS.md, PRESENTATION_LOG.md and this task. External full report, NPZ caches, predictions and evidence; no src changes, tuning, installs, training or Pi access.

Analysis complete: baseline gate reproduced, all oracle/ablation seeds scored, remaining switches and failed returns diagnosed without tracker changes. External report and 78 regenerated-cache array comparisons complete. Host tests: 493 passed, seven skipped. Publication blocked: staging and requested author-override commit cannot create shared Git index.lock; no push or merge.
