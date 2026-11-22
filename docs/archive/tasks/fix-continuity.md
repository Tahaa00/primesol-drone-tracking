# Opt-in continuity fix

Scope and evaluation follow the user task recorded in `.agent/task.md`. Only continuity matching, stale-active reuse, bounded gap-dependent match gates and associated tests/evidence are authorized. No network, installs, training, Pi, commits or deployment. Default remains off. Outputs: `.agent/out/`; final handoff: `.agent/summary.md`.

Completed: twenty new unit tests; full suite 513 passed/seven skipped. OFF matches all 36 pre-change outputs. Three ON variants scored; KEEP OFF due to cal500 and LOVO regressions. Evidence `.agent/out/report.md`, handoff `.agent/summary.md`. No commit.
