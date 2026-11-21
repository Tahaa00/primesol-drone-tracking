# Opt-in re-entry size gate

Owner: Taha; branch task/fix-sizegate. User-authorized scope: src/primesol/skytrack.py, tests/test_sizegate.py, scripts/eval_sizegate.py, this task, README.md, required STATUS/RESULTS/LEARNINGS/PRESENTATION_LOG records, .agent/summary.md and .agent/out/ evidence.

Preserve deployed defaults byte for byte; add only capped gap-dependent re-entry size gating. Evaluate cal500, L0, L1 and FPs-only five-seed practice replays plus all three LOVO folds. No network/pull (explicit user constraint), installs, training, Pi, commits or background commands. All generated artifacts stay under .agent/out/ except the requested summary.

Completed: opt-in capped linear mode; original/fixed bytes verified across all replays; three ON variants and all three LOVO folds scored. Recommendation: keep OFF (cal500 unchanged; L0/hard LOVO regression). Full suite 506 passed, seven skipped on Apple M3 Pro CPU. All measurements reused practice data, not blind; no commit.
