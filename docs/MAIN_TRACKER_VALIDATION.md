# Current-main motion history: fixed cached-detection check

On Darwin arm64 CPU, main `f952e777f9c663b6d79a5b4a10f3ec93080a8593`
produces byte-identical six-column predictions on all three existing practice
caches with its default motion-history weight 2.0 and with weight 0.0. This
establishes parity for these inputs; it establishes neither a real-video gain
nor current-main Pi/Hailo performance.

This is a historical source-pinned check: that commit defaulted to weight2.
Deployment now defaults to weight0 after the separate actual-Pi gate. The
commands below explicitly select both weights so later defaults cannot change
the experiment.

## Controls

Both runs use the unchanged current-main evaluator and tracker, the same three
existing 832-pixel detector NPZ caches, camera correction off and every other
TrackerConfig field at its default. The only override is
`{"match_motion_weight": 0}` for the baseline; the other run has no config file.
All 2,599 cached frames are processed. Ground truth is used only for scoring.
No detector is run, no model is trained, and no parameter search is performed.
The interim B960 model and both compiled HEFs are absent from this experiment.
Legacy caches lack a detector-weight hash, so this check does not establish
new detector lineage or cross-resolution equivalence.

Reproduce with the existing practice-cache and video collection roots:

```bash
printf '%s\n' '{"match_motion_weight":0}' > motion0.json
printf '%s\n' '{"match_motion_weight":2}' > motion2.json
python scripts/eval_idlayer.py --cache-dir "$CACHE_ROOT" --videos "$PRACTICE_ROOT" --out runs/motion0 --config motion0.json --camera-correction off
python scripts/eval_idlayer.py --cache-dir "$CACHE_ROOT" --videos "$PRACTICE_ROOT" --out runs/motion2 --config motion2.json --camera-correction off
```

## Results

Every per-video MOT file is byte-identical between the two settings. All
per-video and pooled score fields also match exactly:

- Easy: IDF1 0.901320.
- Medium: IDF1 0.955959.
- Hard: IDF1 0.663126.
- Pooled: IDF1 **0.780364**, MOTA **0.772462**, **7 identity switches**, 10
  predicted IDs, 355 false positives and 456 misses.

These three reused practice clips are not independent generalization evidence.
The measured tracker-only means were 0.145 ms/frame with weight 0 and 0.169
ms/frame with weight 2 in sequential finite runs. They exclude video decode,
detection, stabilization, cache I/O and MOT writing and are not end-to-end FPS
or a controlled speed claim. No warmup exclusion or repeated timing study was
performed.

The external evidence bundle retains both run reports, both prediction sets,
source and cache hashes, and `current_main_motion_comparison.json` with exact
score/byte-equality checks. Machine-specific artifact locations are in the
shared handoff log. Source, caches, weights and predictions are not committed.

The separate [tracker-only actual-Pi gate](PI_MAIN_MOTION_AB.md) is now complete;
full integrated-runtime device validation remains separate. Earlier
HEF/CNN scores in [CNN_PI_AB.md](CNN_PI_AB.md) use their explicitly frozen older
tracker and cannot be assigned to current main.

Validation: existing Python 3.14 environment on Darwin arm64 CPU, **406 tests
passed, 4 skipped**. No training occurred in this host test or cached replay.
