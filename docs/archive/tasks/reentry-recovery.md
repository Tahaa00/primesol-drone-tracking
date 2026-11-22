# Re-entry recovery

Owner: Taha; branch task/reentry-recovery.
Scope: src/primesol/skytrack.py; new src/primesol/appearance.py; scripts/export_reentry_appearance.py; scripts/eval_reentry_appearance.py; tests/test_reentry_appearance.py; configs/reentry_appearance.json; docs/archive/REENTRY_APPEARANCE.md; README and required shared records.
Use cached detections only; default outputs must retain baseline bytes. Two groups: easy+medium and hard. At most 24 configurations; select on training group only. No Mac training, no model artifacts in git, no push.

Completed experiment; accuracy goal unmet. Default MOT byte-identical to main on both three-cache sets. Fixed 24-config grid rejects promotion in both capture-group directions. 443 tests pass, six skipped. Frozen baseline, all component metrics and cost documented in docs/archive/REENTRY_APPEARANCE.md; external report is appearance_report.md. Git author/config/index writes are blocked by sandbox; no push.

Round 2: user authorizes up to 30 cal500 configurations for tie-only appearance, low-score LOST-only revival and conditional size gate; update existing scoped files and external round2_report.md. No push; commit as Tahaa00.

Round 2 complete:29fixed cal500 configurations; no promotion, frozen baseline4/11 and IDF1 .800330. Lazy tie inference, low LOST-only recovery, conditional size5 covered by tests. BothLOGO directions baseline;459tests passed6skipped. External round2_report.md and detailed existing report updated; no push.

Round-two local commit branch: task/reentry-round2, same scoped work; original worktree metadata remains read-only, so a separate staging index is used.
