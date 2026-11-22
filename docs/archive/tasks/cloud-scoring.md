# Balance cloud re-entry evidence and test its incremental value

Owner: Almoez. Branch: `task/cloud-scoring`.

User-authorized: fix old-versus-new identity scoring, retest, and assess whether
the cloud adds recovery value beyond the validated tracker.

Scope: `src/primesol/cloud_term.py`, `scripts/eval_cloud.py`,
`tests/test_cloud_term.py`, `tests/test_eval_cloud.py`, new
`tests/test_cloud_scoring.py`, `scripts/bench_cloud_recovery.py`,
`docs/archive/CLOUD_SCORING.md`, `docs/archive/cloud_scoring_results.json`, this task,
README and required STATUS/RESULTS/LEARNINGS/DECISIONS/PRESENTATION_LOG records.

Keep particle dynamics, detector, stabilizer, shared types, tracker formulas,
and deployment defaults unchanged. Use bounded relative old/new evidence with
neutral fallback when no cloud evidence exists. No new dependencies.

Acceptance: reproduce equal-belief birth bias, verify corrected finite and
neutral costs, run existing integration tests, then compare cloud off, legacy
cloud, corrected cloud without negative evidence, and corrected full cloud on
identical leave/return and new-target inputs. Include a simple unimodal motion
control to assess whether particles add value; check motion-history opt-in
separately. Freeze choices before fresh seeds, report wrong recoveries as well
as successful ones, and record runtime and all regressions.

Provide the same paired runner for labelled real detection caches/GT. Those
inputs are external to GitHub and currently unavailable here; synthetic results
cannot establish real-video benefit or redundancy. Keep cloud off unless real
evaluation supports adoption. Only the lead merges.

Completed: reproduced neutral-evidence birth bias; repaired finite bounded relative costs; added 22 test cases and a paired synthetic/real-cache runner. AMD EPYC 9V74 hosted CPU: 131 focused passed; integrated-main full 451 passed, six failed (five missing dependencies, one existing timing guard), three skipped. Evaluated 2,340 synthetic replays / 360,360 frames, including fresh seeds and explicit motion weight 2. Keep cloud off: fresh full/off same-ID returns 153/180 vs 161/180; wrong reuses 48 vs 37. Full evidence: docs/archive/CLOUD_SCORING.md and docs/archive/cloud_scoring_results.json. Real-input replay and Pi timing remain pending; ready for lead review, no merge by this task.
