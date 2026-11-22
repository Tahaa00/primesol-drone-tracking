# Paired actual Pi F3 evaluation

Owner: Taha. Branch: `task/cnn-pi-ab-results`, fresh from main after the Case2 benchmark merge.

Scope: `docs/archive/CNN_PI_AB.md`, this task, README index and required
STATUS/RESULTS/LEARNINGS/DECISIONS/PRESENTATION_LOG records. Runtime, trainer,
model weights and evaluator code remain unchanged. Training/export reporting is
owned by the separate CNN worker.

Acceptance:
- Same three original practice clips, each SHA/size verified.
- Six actual CNN-on runs: retained64-entry and corrected500-entry HEFs × three videos.
- Pair each against its own frozen CNN-off predictions, independently rescore all four cases.
- Frozen Fara-val three-frame model, original card threshold/Ggate0.5/max20;
  detector confidence admission remains0.05 on both sides.
- Camera correction/cloud/rendering off, OpenCV decoder, ordered async4, no per-video tuning.
- Validate exact six-column MOT, frame count, bounds and unique frame-ID rows;
  preserve source/model/HEF/input hashes, timing, temperatures and failures.
- Select one global configuration; preserve negative results and all model variants.

Result: retain500-entry HEF with CNN off. The F3 gate lowers its pooled IDF1
0.800330→0.730255 and adds an identity switch. The64-entry model gains only
0.002149 IDF1 with an extra switch and remains below the500-entry/off result.
No runtime default or threshold changes are justified. Artifacts remain outside git.
