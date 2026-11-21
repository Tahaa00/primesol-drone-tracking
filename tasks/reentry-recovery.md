# Re-entry recovery

Owner: Taha; branch task/reentry-recovery.
Scope: src/primesol/skytrack.py; new src/primesol/appearance.py; scripts/export_reentry_appearance.py; scripts/eval_reentry_appearance.py; tests/test_reentry_appearance.py; configs/reentry_appearance.json; docs/REENTRY_APPEARANCE.md; README and required shared records.
Use cached detections only; default outputs must retain baseline bytes. Two groups: easy+medium and hard. At most 24 configurations; select on training group only. No Mac training, no model artifacts in git, no push.

Completed experiment; accuracy goal unmet. Default MOT byte-identical to main on both three-cache sets. Fixed 24-config grid rejects promotion in both capture-group directions. 443 tests pass, six skipped. Frozen baseline, all component metrics and cost documented in docs/REENTRY_APPEARANCE.md; external report is appearance_report.md. Git author/config/index writes are blocked by sandbox; no push.
