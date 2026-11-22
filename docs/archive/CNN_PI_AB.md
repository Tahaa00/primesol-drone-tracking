# Paired F3 CNN evaluation on the actual Pi

2026-11-21. **Keep the 500-entry HEF with CNN off across this fixed Pi comparison.**
The frozen F3 filter lowers that model's pooled IDF1 from 0.800330 to 0.730255,
lowers hard-video IDF1 from 0.760902 to 0.635514, and increases switches 9→10.
No threshold, class count, tracker parameter or per-video setting was selected
on practice data. These three already-used clips are evaluation evidence,
not independent generalization or statistical-significance evidence.

## Fixed experiment

Hardware: Raspberry Pi 5 + Hailo-8, installed HailoRT 4.23, Python 3.13.5,
NumPy 2.2.4, OpenCV 4.10.0, SciPy 1.18.1. OpenCV uses four threads and OpenBLAS one.
ONNX Runtime is absent; F3 runs through the existing OpenCV CPU backend.
No runtime installation, model training or new pretrained-model download occurred.

Each HEF uses its own previously frozen CNN-off baseline. Six new actual
CNN-on runs process every frame of easy 511, medium 713 and hard 1375. Both sides
use the same source files, image dimensions, detector, tracker, confidence
admission 0.05, camera correction off, cloud off, OpenCV decoding and ordered
async 4 inference. Rendering is off for these measurements. Original source
videos match the local originals by SHA256 and size. Practice GT is read only
by the separate score-only evaluator after predictions have been written.

The only added operation is the existing G gate: YOLO confidence≥0.5 bypasses
CNN; weaker boxes are scored, highest confidence first, at most 20 per frame,
and retained at the frozen Fara-val threshold0.17765314877033234. Detector
confidence remains the tracking score. No score fusion, lower detector
threshold, threshold search or practice-frame training is introduced. Zero
boxes were capped in all six runs.

Model provenance:

- F3: 20 Colab epochs, checkpoint selected at epoch 2 by Fara validation; three
  temporal channels. ONNX SHA256
  `2140fcfdc8ca8bf728fa5c124cadbbc80447007f816b59e5f2adc18d49f5b4d2`.
- Frozen model-card SHA256
  `5c55f12a5334e47909194bc35142b156ec281a21933c79cfa8a9b5b4a5f60d68`;
  threshold source is `Fara val only`. Training/export diagnostics belong to
  the separate CNN training report; no checkpoint was reselected here.
- Retained64-entry-calibration HEF SHA256
  `916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f`.
- Corrected500-entry-calibration HEF SHA256
  `91c091216b53c1a2ec0e67002b5db37e4f8e9ffc7039513c1decc70b192d426c`.
- Frozen staged pipeline SHA256
  `bd4d71440178631bd859dad1ce085f1a2ba23fa559d11f2e7c5222938b9c5fef`.
  Runtime results refer to that controlled staged source, not an unmeasured
  main-branch implementation. Module hashes accompany the raw metadata.

Applicability: these runs use the frozen staged SkyTracker SHA256
`d92a87e8d1073a84ad4b14cf43a98e626e9227c0eabddfa539e78a33abfa88bc`. Later main-branch motion-history changes
(integrated by22711dd) were not present and are not evaluated by this result.
The interim B960 checkpoint trained on practice footage is not used here;
the two evaluated HEFs retain the hashes listed above. A future current-main
comparison must be labeled separately and must not inherit these metrics.

## Tracking results

All four saved-prediction cases were independently scored with
`scripts/baseline_eval.py --score-dir` at IoU 0.5. Rescored off-baselines exactly
reproduce the earlier values. The score-only tool reports 2595 GT/prediction
extent frames; each variant actually decoded 2599 source frames.

- **64-entry HEF, CNN off:** pooled IDF1 **0.738428**, MOTA **0.753547**,
  **9 switches**,12 predicted IDs. Easy/medium/hard IDF1:
  **0.903990 /0.956802 /0.590397**.
- **64-entry HEF, F3 on:** pooled IDF1 **0.740576**, MOTA **0.754103**,
  **10 switches**,12 predicted IDs. Easy/medium/hard IDF1:
  **0.903990 /0.956802 /0.593450**. The small pooled increase 0.002149 adds a
  switch and does not make this the best global configuration.
- **500-entry HEF, CNN off:** pooled IDF1 **0.800330**, MOTA **0.749374**,
  **9 switches**,12 predicted IDs. Easy/medium/hard IDF1:
  **0.903306 /0.797732 /0.760902**.
- **500-entry HEF, F3 on:** pooled IDF1 **0.730255**, MOTA **0.748818**,
  **10 switches**,13 predicted IDs. Easy/medium/hard IDF1:
  **0.903306 /0.798235 /0.635514**.

With the 500-entry HEF, F3 changes pooled false positives 487→479 but misses 405→414.
The gate rejects 7/54/166 detector boxes on easy/medium/hard; those are rejected
candidate counts, not ground-truth false-positive counts. The corresponding64
counts are 4/66/174. A small reduction in false boxes does not demonstrate better
identity continuity. This experiment does not establish which particular
rejected observation caused the hard-video assignment divergence; that would
require a separate decision trace. Fara-val negative-patch rejection is not
presented as practice-video false-alarm performance.

## Actual runtime

Complete CNN-on video decode → actual Hailo detection → F3 gate → SkyTracker →
six-column writing, with no rendering, warmup exclusion or cached detections:

- 64-entry HEF easy/medium/hard: **70.86 /64.89 /56.56 FPS**. Per-frame CNN
  mean latency **2.28 /3.96 /5.65ms**, p95 **5.07 /12.78 /19.93ms**.
- 500-entry HEF easy/medium/hard: **73.32 /66.42 /55.87 FPS**. CNN mean latency
  **2.25 /3.61 /5.80ms**, p95 **4.84 /10.66 /20.61ms**.
- 500-entry end-to-end frame-read→ordered-write latency p50/p95:
  easy 53.22/62.79ms, medium 55.75/82.26ms, hard 62.48/118.24ms. These include
  ordered queue waiting. Stage timings overlap and must not be summed.

Pipeline throughput excludes initial HEF/CNN model setup; outer times are also
recorded. Source frame counts remain 511/713/1375. The six runs were serialized
under the shared benchmark lock. Board temperature rose 48.8→78.5°C; sampled
flags remained 0xe0000, with no current low-bit flags at those sample points.
These are finite-clip measurements, not a continuous thermal guarantee or a
paired cold-start speed experiment; off/on runs occurred at different times.
The CNN stage itself was measured on every decoded frame, including frames
with no eligible boxes. mAP@50 is not measured by this experiment.

## Evidence and decision

All six runs completed without caps or inference errors. Output checks cover
exactly six finite columns, valid integer frame/ID, positive boxes within the
1920×1080 source and no duplicate frame-ID rows. Source/HEF/card/ONNX/video
hashes and per-run timing/temperature controls are preserved. No raw weights,
videos or prediction data are committed.

External `cnn_f3_results` artifacts contain `hardware_validation.json`,
`validation.json`, `paired_metrics.json`, canonical per-video MOT and summary
JSON under `hef64`/`hef500`, and four independently generated
`scored_off64`/`scored_on64`/`scored_off500`/`scored_on500` reports. Corresponding
OFF inputs are the retained64/500 canonical prediction sets in the calibration
validation artifacts. Exact machine locations remain in the shared handoff log.

Among these fixed, eligible Pi configurations, the global choice remains
**500-entry HEF, camera correction off, CNN off,
cloud off**. F3 remains an optional frozen artifact for further independent
evaluation. Its negative result does not justify lowering the validation
threshold or selecting different models per practice video. The current full
hard-video cal500/CNN-off backup therefore remains the selected demo.

Documentation branch checks on Darwin arm64 CPU:367 tests passed,6 skipped, one existing pandas warning. Runtime/trainer/evaluator sources and all model artifacts are unchanged.

After integrating main22711dd records, the combined Darwin arm64 host suite passes404 tests,6 skipped. Runtime, tests and binary artifacts exactly match that upstream main; this branch changes documentation only. Passing those host tests does not validate the newer tracker on the Pi or change the frozen measurement provenance above.
