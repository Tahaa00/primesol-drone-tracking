# Actual Pi main-tracker adoption gate

Owner: Taha. Branch: `task/pi-main-motion-results`, following the separate
cached-detection main-tracker validation report.

Scope: `docs/archive/PI_MAIN_MOTION_AB.md`, this task, README and required
RESULTS/LEARNINGS/PRESENTATION_LOG/STATUS. No tracker, runtime or default edits;
root owns a separate default-only decision after reviewing this evidence.

Acceptance:
- Create a new copied Pi stage; retain the original F1 comparison stage unchanged.
- Replace only `src/primesol/skytrack.py` with mainf952e77, verifying every Python source hash.
- Actual cal500 inference, CNN/cloud/camera correction off, OpenCV, async4.
- Six complete runs: fixed motion weight0 versus existing default2 × three clips.
- Independent score-only evaluation; compare weight0 bytes with old cal500-off reference.
- Preserve all source/module/model/video hashes, configs, timing and thermal state.
- No B960 detector, cached detector boxes, training, parameter search or per-video settings.
- Report both quality and throughput tradeoffs without claiming full-current-main validation.

Result: motion0 is byte-identical to the previous cal500/CNN-off result on all
three clips. Motion2 keeps easy/medium unchanged but lowers pooled IDF1
0.800330→0.778664 and hard0.760902→0.722331, despite switches9→8 and slightly
higher MOTA. Retain the validated deployment setting; keep motion2 experimental.
