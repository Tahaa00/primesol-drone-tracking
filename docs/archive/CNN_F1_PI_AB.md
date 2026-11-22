# One-frame CNN: paired actual-Pi ablation

2026-11-21. Keep the global 500-entry HEF configuration **CNN off**. F1 removes exactly one false-positive output row on the hard clip, with no improvement in misses, switches or predicted-ID count, while adding CPU cost. No threshold or per-video configuration was selected from these results.

## Controlled experiment

Six complete video-to-Hailo-to-SkyTracker runs on Raspberry Pi 5 + Hailo-8, installed HailoRT 4.23, compare F1 ON with each retained HEF's own frozen OFF outputs. Both sides retain camera correction OFF, cloud OFF, OpenCV decoding, four ordered async inference slots, detector admission 0.05/high threshold 0.5 and compiled NMS threshold 0.05. The CNN gate is the existing G rule at 0.5, maximum 20 boxes. There is no lower detector threshold in the ON runs.

This causal comparison uses the older staged runtime: pipeline SHA256 `bd4d71440178631bd859dad1ce085f1a2ba23fa559d11f2e7c5222938b9c5fef`, tracker `d92a87e8d1073a84ad4b14cf43a98e626e9227c0eabddfa539e78a33abfa88bc`. Its files were checked unchanged. It does not benchmark the later main-branch runtime; that has a [separate validation](PI_INTEGRATED_VALIDATION.md).

The public CLI accepts three-frame cards. An experiment-only wrapper calls `load_filter(..., expected_frames=1)` and sends `[frames[-1], frames[-1], frames[-1]]` to the runner. A spy assertion verifies that all three channels use the current frame, matching the B1 semantics in the existing evaluator. No public CLI or model source was changed.

F1 selected epoch 6 in the original Colab run; its own frozen Fara-val threshold is `0.04738084226846695`. It does not reuse the F3 threshold. Training, export checks and Drive recovery are recorded in [CNN_COLAB_RESULTS.md](CNN_COLAB_RESULTS.md).

## Results

All metrics below are actual-Pi predictions scored by `baseline_eval.py` against the same three practice GT files. Pooled metrics are calculated from combined counts rather than averaged video metrics. OFF baselines are the frozen calibration comparison outputs; full OFF per-video results are in the [compiler handoff](../../scripts/hailo/HANDOFF.md).

- **64-entry HEF pooled, OFF → F1:** IDF1 0.7384275252 → 0.7383552177; MOTA 0.7535465925 → 0.7535465925; switches 9 → 9; predicted IDs 12 → 12; misses 415 → 416; false positives 462 → 461.
- **500-entry HEF pooled, OFF → F1:** IDF1 0.8003300330 → 0.8004401045; MOTA 0.7493741307 → 0.7496522949; switches 9 → 9; predicted IDs 12 → 12; misses 405 → 405; false positives 487 → 486.
- **64 F1 easy / medium / hard:** IDF1 0.903306301 / 0.956802063 / 0.590541534; MOTA 0.955828221 / 0.921188630 / 0.606679960; switches 3 / 2 / 4; predicted IDs 3 / 4 / 5; misses 30 / 28 / 358; false positives 3 / 31 / 427.
- **500 F1 easy / medium / hard:** IDF1 0.903306301 / 0.797731569 / 0.761087969; MOTA 0.955828221 / 0.886304910 / 0.613160518; switches 3 / 1 / 5; predicted IDs 3 / 4 / 5; misses 30 / 24 / 351; false positives 3 / 63 / 420.

Independent re-scoring matched every per-video and pooled result field except metadata. For 500, easy and medium MOT files are byte-identical to OFF; hard has exactly one old row removed and no added row. The IDF1 increase is 0.000110072, with no material identity-continuity improvement. The [three-frame experiment](CNN_PI_AB.md) also failed the deployment gate; neither trained CNN is enabled globally.

## Throughput and output QA

Complete decoded frame counts are easy 511, medium 713, hard 1,375 (2,599 total per HEF). Scorer extent totals 2,595 because GT/prediction extent differs from decoded-video length; this is not evidence of dropped decoding frames. Each output has exactly `frame,id,left,top,width,height`, unique frame/ID pairs, finite clipped boxes and positive dimensions.

- **64 F1 easy / medium / hard:** 72.260 / 68.238 / 61.300 FPS; mean CNN time 2.077 / 2.910 / 3.717 ms; rejected candidates 2 / 10 / 40.
- **500 F1 easy / medium / hard:** 71.980 / 69.051 / 60.871 FPS; mean CNN time 2.070 / 2.747 / 3.739 ms; rejected candidates 1 / 11 / 44.

These are full decode/inference/filter/tracker/MOT runs without rendering, excluding model initialization. Candidate rejections are not automatically false positives: only GT scoring determines the final counts. Pi CPU used OpenCV four threads, OpenBLAS one thread, existing Python 3.13.5/OpenCV 4.10.0/NumPy 2.2.4/SciPy 1.18.1. Board temperature reached 79.6°C; sampled throttle flags were `0xe0000` with current throttling bits clear. No installations, clock changes or device resets were made.

## Artifact provenance and limits

SHA256:

- F1 model: `7f73232220296f58cd83592641dfad96a246f12c6a690bf112fbfc5f315104b9`.
- F1 card: `71e42d6c784202771e7f2bd9e18e5fc434e797d601407bfd5b48f9de3a1d166a`.
- 64-entry HEF: `916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f`.
- 500-entry HEF: `91c091216b53c1a2ec0e67002b5db37e4f8e9ffc7039513c1decc70b192d426c`.

External handoff bundle `_pi_pipeline_out/cnn_f1_results/` retains `hardware_validation.json`, `validation.json`, `paired_metrics.json`, `hef64/`, `hef500/` and independent `scored_on64/` / `scored_on500/` reports, including wrapper/module/model/video hashes and timing summaries. Models, raw MOT and videos remain outside git. Source-video hashes are shared with the [integrated report](PI_INTEGRATED_VALIDATION.md).

These are three reused evaluation clips, not a blind generalization result. Easy and medium share a capture identifier and should be grouped when assessing independence. No practice GT was used for training or threshold fitting in this experiment; no B960 checkpoint was loaded. Detector mAP and native failed-fence recovery are not measured here.
