# PrimeSol: real-time drone detection + tracking

CF Hackathon 2026, Fara Technologies challenge. Detect drones at high FPS and keep a consistent ID per drone.

Detector: OPEN, decide after benchmark on the Pi. Option A: YOLOv8s (default in code; Hailo Model Zoo ~491 FPS on Hailo-8 at 640, batch 1). Option B: YOLO11s (Model Zoo ~111 FPS; possibly more accurate, compile path less proven). Both go Ultralytics .pt -> ONNX -> Hailo DFC -> .hef.
Deployment target: static ONNX (opset 11, height 576 × width 1024) → Hailo-8 `.hef` on Raspberry Pi 5 + AI HAT+. TensorRT is not used: it runs only on NVIDIA GPUs/Jetson, not on the Hailo-8.
Compile ONNX with the Hailo Dataflow Compiler on x86 Linux (Colab); compilation runs there, not on the Pi or Mac.
Tracking: BoT-SORT/ByteTrack → re-ID gallery for re-entry → MOT eval. The Python pipeline supports Ultralytics weights and Hailo inference. Measured Pi results apply to the frozen sources recorded below; newer tracker changes require separate device validation.

Source-pinned motion-history check: [fixed cached-detection comparison](docs/MAIN_TRACKER_VALIDATION.md). All three cached outputs match between weights0/2. The separate [actual-Pi tracker comparison](docs/PI_MAIN_MOTION_AB.md) is complete; full integrated-runtime device validation remains separate.

Motion-history matching remains opt-in after the actual-Hailo adoption check;
the deployment default is `match_motion_weight=0.0`. Explicit weight2 remains
available through `eval_idlayer.py --config` for independent experiments; the
[synthetic benchmark](docs/CROSSING_MOTION.md) enables it explicitly.
The [deployment gate task](tasks/motion-deployment-gate.md) records the limited change;
[actual Pi evidence](docs/PI_MAIN_MOTION_AB.md) retains the IDF1/switch tradeoff.

Visible-ID short-gap matching: [report and limits](docs/VISIBLE_ID_RETENTION.md),
[paired synthetic benchmark](scripts/bench_visible_ids.py),
[real-cache switch diagnosis](scripts/diagnose_visible_ids.py),
[regression tests](tests/test_visible_ids.py), [raw evidence](docs/visible_id_results.json)
and [task](tasks/visible-id-retention.md). The bounded uncertainty penalty remains
opt-in (`match_uncertainty_penalty=true` in evaluator config); real cal500/Pi
adoption is pending, and the live demo defaults are unchanged.

For submission, run the video pipeline on each sequence. It writes **`detection.txt` beside the video**, with one or more headerless rows for every frame, starting at 1. Each row contains `frame,id,left,top,width,height,time_got_frame,time_answer`. The box uses original-image pixels. Both times are Unix seconds and are shared by all rows for that frame. An empty frame gets ID `-1` and a zero box. See the [organisers’ result specification](RESULT_FORMAT.md).

Export: `python scripts/export.py --weights weights/best.pt --imgsz 576,1024`.
Tests: `python -m pytest -q tests` (install pytest separately).
Ultralytics uses [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

Start with [AGENTS.md](AGENTS.md). Results: [docs/RESULTS.md](docs/RESULTS.md).

Interim fine-tuned detector for tracking tests: [weights/README.md](weights/README.md)

Current detector training run (YOLOv8s, Colab A100): [notebooks/train_yolo_colab_v4.ipynb](notebooks/train_yolo_colab_v4.ipynb), explained for the team in [docs/TRAINING.md](docs/TRAINING.md).

After cloning, turn the commit hook on once: `git config core.hooksPath .githooks` (every commit then needs an entry in `PRESENTATION_LOG.md`, see `AGENTS.md` §1).

Contract tests: [tests/test_mot_format.py](tests/test_mot_format.py). Stack decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

Hailo compilation: [scripts/hailo/compile_hef.py](scripts/hailo/compile_hef.py),
with setup, commands and NMS limitations in [scripts/hailo/README.md](scripts/hailo/README.md),
and verified continuation state in [scripts/hailo/HANDOFF.md](scripts/hailo/HANDOFF.md). Dedicated CPU Colab setup: [driver](scripts/hailo/run_compile_colab.py), [Drive API recovery](scripts/hailo/run_compile_api.py), [compile-only resume](scripts/hailo/resume_compile_colab.py), [notebook](notebooks/compile_hailo_334_cpu.ipynb).

Pi runtime benchmark (NumPy/OpenCV/HailoRT only): [scripts/pi/bench_pi.py](scripts/pi/bench_pi.py).
Run `python3 scripts/pi/bench_pi.py --mode full --hef drone.hef --video clip.mp4 --decoder ffmpeg --decode-scale --frames 300 --out mot.txt --json results.json`.
Use `--mode decode --video clip.mp4` to compare OpenCV and ffmpeg, or `--mode infer --hef drone.hef` for inference only.
Warmup defaults to 30 additional frames; measurements exclude warmup, while MOT output includes it.
Full mode defaults to ffmpeg with HEF-sized letterboxing and async InferModel with `--inflight 4`; latency includes queue waits and MOT writes.
Use `--decode-proc` for decoding in a child process with shared frame slots, `--inflight 1/2/4/8` to sweep concurrency, and `--sync` for the blocking InferVStreams baseline.
Use `--decoder opencv` or `--decoder ffmpeg --no-decode-scale` for native-resolution decode.
Async infer time is submission to callback; NMS conversion is measured under postprocessing.
Measured on Pi 5 + Hailo-8 (stock yolov8s_h8.hef): `--inflight 2` 124.5 FPS (p50 21.7 ms), `--inflight 4` 135.9 FPS (p50 31 ms); `--decode-proc` gave no gain.
The HEF must expose one NHWC image input and one HAILO_NMS_BY_CLASS output; RGB bytes are submitted to inference.
Stock multi-class HEFs track all classes together; use the one-class drone HEF for the drone demo.
Placeholder tracker: [src/primesol/simple_track.py](src/primesol/simple_track.py); synthetic ID tests: [tests/test_simple_track.py](tests/test_simple_track.py).
Custom 576×1024 drone HEF compiled with DFC 3.34 and ran on existing HailoRT 4.23: **115.76 FPS**, p50/p95 **36.68/45.17 ms** at inflight 4 (683 measured frames; placeholder tracker, CNN/ID layer excluded; quantized accuracy pending).
Task scope: [tasks/hailo-pi.md](tasks/hailo-pi.md). Stock-model Pi throughput is measured in docs/RESULTS.md; custom detector benchmark and limits are in scripts/hailo/HANDOFF.md.
Full Colab training, CPU export-reference checks and paired deployment evidence: [CNN results](docs/CNN_COLAB_RESULTS.md). Both Colab CNN models, exports and paired Pi ablations are complete. Retain CNN off for the global demo; the one-frame filter removed one false-positive row without changing misses or ID switches.

## Baseline evaluation

```bash
python scripts/baseline_eval.py --weights weights/best.pt --videos data/practice --tracker configs/bytetrack_drone.yaml --out runs/baseline/bytetrack
python scripts/baseline_eval.py --weights weights/best.pt --videos data/practice --tracker configs/botsort_drone.yaml
python scripts/baseline_eval.py --score-dir data/practice --videos data/practice
```

Each sequence folder should contain `video.mp4` (preferred), or a single other `.mp4`, `.avi`, or `.mov` video. Files starting with `preview` are ignored. Optional ground truth is `gt/gt.txt` or `gt.txt`. By default the baseline writes `detection.txt` beside each video and saves its reports under `runs/baseline/<weights stem>_<imgsz>/`. An explicit `--out DIR` puts results under `DIR/<sequence>/detection.txt` and reports in `DIR`.

Both tracker configs load in Ultralytics 8.3.253 without changing tuning. Reports record the tracker config path and its YAML `tracker_type`.

To score existing results, pass the directory containing `<sequence>/detection.txt` to `--score-dir`. The scorer also accepts the historical flat layout `<sequence>.txt` and six-, seven- or nine-column MOT files. Empty-frame rows count toward frame coverage and contribute zero detections. Missing predictions count as misses for sequences with GT. Score-only reports go to `runs/baseline/score_<dirname>` by default.

Options: `--tracker configs/bytetrack_drone.yaml --out runs/baseline/example --imgsz 832 --conf 0.1 --device auto --iou 0.5`. Add `--save-video` for annotated MP4s. Auto device selects MPS, then CUDA, then CPU. FPS includes decode, inference, tracking and MOT writing; the first ten frames per sequence are excluded unless the video has ten frames or fewer. Annotation and encoding are excluded. Overall scores aggregate GT sequences with motmetrics; overall timing includes every sequence. Metrics use fractions, and MOTP is mean matched IoU distance (lower is better).

Implementation: [scripts/baseline_eval.py](scripts/baseline_eval.py), [src/primesol/evaluation.py](src/primesol/evaluation.py). Regression tests: [tests/test_baseline_eval.py](tests/test_baseline_eval.py). Task: [tasks/baseline-eval.md](tasks/baseline-eval.md).

## Case 2 re-entry benchmark

Run BoT-SORT and SkyTracker on the same saved YOLO detections, then compare how many
returning drones kept their original ID. Follow the [setup guide](scripts/case2/README.md)
and use the [AI handoff prompt](scripts/case2/AI_PROMPT.md) to repeat the benchmark
with a teammate's checkpoint.

## Possibility-cloud measurement and offline demo

[scripts/eval_cloud.py](scripts/eval_cloud.py) reuses detection/camera caches and the existing scorer. It accepts the ID-layer evaluator's inputs and defaults to cloud off, as does the offline demo renderer. Use `--cloud` for an experiment. An explicit `--cloud-weight` or `--pd-maps DIR` also selects the cloud for compatibility with saved experiments. `--no-cloud` overrides either setting. The evaluator writes six-column MOT, per-sequence decision CSVs and `results.json`. Both offline cloud tools replay the cached camera transforms for comparability with the original cloud experiments. The cloud now contributes bounded old-versus-new log odds: equal support is neutral, and the relative new-ID contribution is zero. Use `--no-gt` for unlabelled caches.

[scripts/cache_pd_maps.py](scripts/cache_pd_maps.py) skips preview videos and accepts `--cache-dir DIR` to validate source FPS, dimensions and frame counts against detection caches. Maps include frame alignment metadata and stay outside the repository. [scripts/render_cloud_demo.py](scripts/render_cloud_demo.py) takes `--video`, `--cache`, `--pd-maps` and `--out` for an offline 720p overlay with ID/confidence boxes, weighted lost-ID ghosts, one-second re-entry labels and a sky-coordinate radar. Drawing is outside tracker timing.

[tests/test_eval_cloud.py](tests/test_eval_cloud.py) covers weighting, per-frame normalized PD delivery, alignment rejection, decision truth and baseline equivalence. Historical cloud measurements are recorded in [docs/RESULTS.md](docs/RESULTS.md) and the [original evaluation report](docs/CLOUD_EVALUATION.md). The [scoring follow-up](docs/CLOUD_SCORING.md), [paired results](docs/cloud_scoring_results.json), [recovery comparison runner](scripts/bench_cloud_recovery.py), [scoring regressions](tests/test_cloud_scoring.py), and [task](tasks/cloud-scoring.md) evaluate whether the corrected feature adds value. Cloud remains off by default pending real-input validation. The new comparison runner accepts detection caches plus matching GT files without requiring source videos, and defaults to camera correction off.

## CNN branch filter

A small post-YOLO checker gives each box a drone probability using three aligned grayscale frames. Runtime: [branchfilter.py](src/primesol/branchfilter.py); training-only network: [cnn_model.py](src/primesol/cnn_model.py). The [task](tasks/cnn-filter.md) lists the scope and acceptance checks. Synthetic regressions: [test_branchfilter.py](tests/test_branchfilter.py).

Set `FARA_YOLO_DATA` to the cleaned split directory and `FARA_YOLO_WEIGHTS` to the existing YOLO weights. Set `CNN_OUT` to a directory **outside this repository**. Dependencies are the existing training environment (Torch, Ultralytics, NumPy, OpenCV, ONNX, SciPy and MOT evaluation dependencies); runtime needs only NumPy/OpenCV, with ONNX Runtime optional. Ultralytics remains AGPL-3.0; no additional dataset or pretrained CNN is introduced.

```bash
python scripts/cnn_make_patches.py --data "$FARA_YOLO_DATA" --weights "$FARA_YOLO_WEIGHTS" --out "$CNN_OUT/patches"
python scripts/cnn_make_patches.py --data "$FARA_YOLO_DATA" --recrop-from "$CNN_OUT/patches" --out "$CNN_OUT/recropped"
python scripts/cnn_train.py --data "$CNN_OUT/patches" --out "$CNN_OUT/three" --epochs 20
python scripts/cnn_train.py --data "$CNN_OUT/patches" --out "$CNN_OUT/one" --frames 1 --epochs 20
python scripts/eval_branchfilter.py --videos "$FARA_PRACTICE_VIDEOS" --weights "$FARA_YOLO_WEIGHTS" --model "$CNN_OUT/three" --model-1 "$CNN_OUT/one" --out "$CNN_OUT/eval"
python scripts/bench_branchfilter.py --model "$CNN_OUT/three/model.onnx"
python scripts/bench_branchfilter.py --model "$CNN_OUT/three/model.onnx" --box-sides 60 100 180
```

Patch mining supports `--limit 200` (source images per split, seeded sample), `--device cpu`, and cached YOLO predictions at conf 0.01/imgsz 832. It verifies every source against `split_report.json`, finds earlier frames within three frame numbers in the same recording/prefix, and repeats the oldest at sequence start. Isolated images repeat the current frame. Positives include each eligible GT box plus three window jitters by default; negatives are hard YOLO false boxes, high-Laplacian-variance texture windows and flat windows. The target is three negatives per positive; at least 40% are hard when available. `stats.json` explicitly reports shortages. NPZ metadata includes `is_seq`, recording `group`, source-box longest side in pixels (`size`), `neg_type`, chosen `box` (float32 N×4), and `src` (image path relative to the dataset root). `--recrop-from` reuses these selections and every metadata array, recomputes only X, and copies YOLO caches; it needs the same split manifest and no detector weights. Outputs created before box/src were saved require fresh mining once. Only selected crops are rendered, through the same runtime `make_patches`, using a temporary disk-backed array.

The trainer defaults to seed 0, batch 256 and 20 epochs, and selects the checkpoint by negative rejection at >=98% Fara val positive recall (AUC breaks ties). The final threshold and grouped metrics use the exported CPU ONNX scores on **Fara val only**, with a small recorded numerical margin for CPU backend rounding. A one-epoch smoke checks plumbing; it does not establish useful drone/clutter separation. `model_card.json` records the threshold, metrics by negative type and sequence flag, model hashes, training hardware and export comparison. `calib_500.npy` contains 250 positive and 250 negative TRAIN patches in uint8 NHWC layout (sampling with replacement if a smoke split is too small).

ONNX inputs are **float32 NCHW, values 0..255**, with temporal channels oldest first; normalization is inside the network. Exports are static `1x3x64x64` and `16x3x64x64`, opset 11; output is one logit per patch. Hailo DFC compilation is still to be verified on x86 Linux. Quantization may change the operating point and requires Fara val recall verification. The one-frame ablation expects current-frame repetition in all channels.

```python
from primesol.branchfilter import BranchFilter, FrameBuffer

bf = BranchFilter(model_path)
buf = FrameBuffer()
buf.push(gray)  # uint8 full-resolution grayscale; push every decoded frame
scores = bf.score(buf.stack(), boxes)  # xyxy pixels, float32 probabilities
# Keep scores >= the threshold in model_card.json; scores become confidence.
```

`prev_shift=(dx,dy)` is optional previous-to-current camera translation; a `(2,2)` array supplies oldest-to-current and previous-to-current translations separately. Weak local correlation uses this fallback, otherwise zero. `align="global"` skips correlation and uses the motion directly (zero when absent). Local phase alignment searches a 1.5x crop with a Hanning window and rounds sampling shifts to pixels. Window sides follow `s=2*max(w,h); side=32 if s<48 else min(512,64*round(s/64))`, allowing integer INTER_AREA shrinking and INTER_LINEAR 2× upscaling. Reflect padding handles image edges. `score(...,conf=yolo_conf,max_boxes=20)` scores the highest confidence boxes, leaves others NaN, and sets `last_capped` if any were omitted. `last_ms` and `total_ms` include patches, alignment, selection, inference and sigmoid. ONNX Runtime uses CPU and pads to the exported batch if needed; larger box counts use one OpenCV DNN forward with a reshaped batch. Runtime imports no Torch or Ultralytics.

[bench_branchfilter.py](scripts/bench_branchfilter.py) measures one- and three-frame patch preparation and complete scoring for 1, 2, 4, 8 and 16 boxes on seeded 1920x1080 texture. It uses one OpenCV thread, 10 warmup calls and the mean of 100 timed calls per case (`--iterations` / `--warmup` override these). Interior crops use slices; alignment correlates a 64x64 current window inside a 96x96 search canvas, then scales motion back to sample full-resolution pixels. Existing checkpoints still load, but this alignment change requires renewed Fara validation before reusing a trained operating threshold.

[eval_branchfilter.py](scripts/eval_branchfilter.py) accepts a collection, one sequence folder or a video path. It caches YOLO conf>=0.05 detections with source/weights metadata, compares baseline conf>=0.1 against CNN filtering with each model's frozen Fara val threshold, matches GT per frame with Hungarian IoU>=0.5, and writes `results.md`, `results.json` and `scored_<video>.npz`. Scored boxes have columns `frame,x1,y1,x2,y2,yolo,cnn` (1-based frame, zero-based xyxy). FP removal and TP loss count the exact baseline boxes removed, while recall/precision/F1 rematch each rule. G keeps YOLO≥0.5 directly and runs CNN only below that fixed design gate; GG repeats G with zero-shift global alignment. B, G and GG share the same frozen model-card threshold; B1 uses its own card. Every CNN rule scores at most 20 eligible boxes by YOLO confidence. Per-rule cap-hit percentages count frames where boxes were omitted. G/GG scores are saved in `scored_G_<video>.npz` and `scored_GG_<video>.npz`; existing B/B1 filenames are preserved. Unscored values are NaN. CPU CNN mean/p95 ms per decoded frame include empty frames; ms/patch is total time divided by actually scored boxes. No-GT removal/loss values are null. Use `--max-frames 150` for a smoke or `--no-gt` for counts/timings only. No practice thresholds, fused rules or per-video settings are selected.

## One-command pipeline and offline video

[run_pipeline.py](scripts/run_pipeline.py) runs video decoding, YOLO detection,
optional camera stabilization, sky ID recovery and timed result writing in one command.
Use an existing detector checkpoint; this command performs inference only. It is
headless and writes no video (the former `--demo`/`--demo-height` radar recording
was removed; see [DECISIONS](docs/DECISIONS.md)).

```bash
python scripts/run_pipeline.py --source "$VIDEO" --weights "$DETECTOR_PT" --device cpu
```

The command writes exactly one file, `detection.txt`, beside the source video.
A successful run is silent. Each frame has at least one eight-field row, including
the frame receipt time and the time the tracker finalized its answer. An empty
frame has ID `-1` and a zero box. See [the result specification](RESULT_FORMAT.md).

Annotated videos are drawn afterwards from the finished MOT with
[render_mot_video.py](scripts/render_mot_video.py): each box is drawn on its own
frame number, so output-support buffering or backfill (which release boxes late)
cannot shift boxes in time. H.264 when OpenCV provides it, otherwise MPEG-4.
Tests: [test_render_mot_video.py](tests/test_render_mot_video.py).

```bash
python scripts/render_mot_video.py --video "$VIDEO" --out runs/demo/tracked.mp4 --title "Pi 5 + Hailo-8"
```

CNN filtering is opt-in: add `--cnn-model "$CNN_ONNX" --cnn-card "$CNN_CARD"`.
The card must identify a three-frame model and a threshold frozen on Fara val;
its ONNX hash is checked when present. YOLO confidence >=0.5 bypasses CNN;
lower-confidence boxes are scored at most 20 per frame, highest confidence first,
and retained at the card threshold. Unscored capped boxes are rejected. Detector
confidence remains the tracker's measurement score. No threshold is tuned on practice data.

Cloud is experimental: `--cloud` enables the lost-ID adapter. Its original
practice evaluation worsened IDF1; corrected scoring still needs real-input
validation. It is disabled by default. No detector/CNN model
or drone count is assumed. This command currently uses Ultralytics inference;
Pi Hailo inference is available through the optional `--hef` adapter below; hardware validation is reported separately.

For an offline presentation backup, reuse the matching detection/camera-transform
NPZ cache with its original video, then draw the result with `render_mot_video.py`. The timestamps in this file measure the replay. Submit the file from live detector inference.

```bash
mkdir -p runs/backup
cp "$VIDEO" runs/backup/video.mp4
python scripts/run_pipeline.py --source runs/backup/video.mp4 --cache "$DETECTION_CACHE"
python scripts/render_mot_video.py --video runs/backup/video.mp4 --out runs/backup/tracked.mp4
```

`--max-frames 150` makes
an explicitly partial preview. Replay timing covers only the stages that use cached inputs. Existing output is retained if
a run fails before completion. Video/cache FPS, dimensions and complete frame counts
must match. Cache provenance must be checked by the caller because the legacy NPZ
format does not store a source video hash.

Tests: [test_pipeline.py](tests/test_pipeline.py). Scope and limits:
[end-to-end task](tasks/end-to-end.md). Optional cloud source and tests:
[cloud.py](src/primesol/cloud.py), [cloud_term.py](src/primesol/cloud_term.py),
[PD cache utility](scripts/cache_pd_maps.py), [cloud tests](tests/test_cloud.py),
[adapter tests](tests/test_cloud_term.py).

### Raspberry Pi Hailo detector

The same command accepts a compiled detector HEF with `--hef`:

```bash
python scripts/run_pipeline.py --source "$VIDEO" --hef "$DRONE_HEF"
```

`--weights`, `--hef` and `--cache` are mutually exclusive. Hailo mode imports the
Pi's existing compatible `hailo_platform` only when requested; it does not need
Torch or Ultralytics. No runtime is installed or upgraded by this command.
HEF metadata sets image dimensions and class count; `--imgsz`/`--device` apply to
YOLO mode. The HEF must have one RGB three-channel NHWC image input and one native
`HAILO_NMS_BY_CLASS` output. Host input is uint8; NMS scores are float32. Image
letterboxing uses 114 padding, RGB conversion and the actual rounded resize shape.
Native normalized yxyx boxes are converted back to clipped source xyxy while
retaining confidence and zero-based class index. SkyTracker consumes boxes and confidence.

All HEF classes are eligible by default. To select a semantic class, use
`--hailo-class INDEX` (repeatable, checked against the actual HEF); this controls
class filtering, never a drone count. A drone-trained HEF is intended. A stock
COCO HEF with every class enabled mixes object categories in the class-agnostic
sky tracker and does not demonstrate drone accuracy. Native HEF NMS can already
suppress scores below its compiled threshold; host filtering cannot recover them.

The adapter uses four bounded asynchronous HailoRT requests by default and
consumes completed frames in source order. `--hailo-inflight 1..16` controls
queue capacity; `--hailo-sync` selects the measured serial diagnostic path.
Input/output buffers stay owned until their ordered consumer is finished, and
outstanding jobs are fenced before device release. All stream/completion waits
have finite 10-second deadlines. Throughput is reported for the complete decode/detection/stabilization/
tracking/output loop, plus CNN/cloud when enabled; HEF configuration
and model load are excluded. CNN/cloud stay disabled unless explicitly requested.
Use the shared Pi benchmark lock and coordinate hardware access before measuring.
A successful stock or cached replay result is not custom detector/CNN evidence.

Substantial premature video EOF now raises before replacing a prior result when
OpenCV supplies a positive frame-count hint. A tolerance of two frames or 1% of
the expected run, whichever is larger, accommodates approximate headers; it is
not proof against every truncated/variable-rate file. Cached replay still checks
its exact frame count. Inference errors release Hailo handles and remove partial
outputs.

Implementation: [hailo_detect.py](src/primesol/hailo_detect.py).
Tests: [test_hailo_detect.py](tests/test_hailo_detect.py) and
[test_pipeline.py](tests/test_pipeline.py). Scope: [Pi pipeline task](tasks/pi-pipeline.md).
The existing HailoRT Python library is MIT licensed; no GStreamer code is used.
Checked sources: [HailoRT 4.23 API](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py)
and [license](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/LICENSE).

The default `--decoder auto` retains OpenCV for all backends. Explicit
`--decoder ffmpeg` uses an owned, full-resolution BGR pipe without scaling source
coordinates. It is a comparison option: the tested FFmpeg output changes downstream
identity assignments, so its throughput must not be promoted without its separate
accuracy score. Short previews close their owned pipe before waiting for FFmpeg,
avoiding a blocked decoder flush; malformed partial frames raise an error.

The pipeline needs no graphical desktop and does not open a window.

Camera correction is explicit: `--camera-correction off` is the default, matching
the shared ID-layer decision; `on` enables CameraMotion for fresh inference or
uses cached transforms for replay. Off bypasses CameraMotion and sends identity
transforms with `blind=False`. The actual custom-HEF medium A/B supports this
existing default: off IDF1 0.956802 versus on 0.830409, with the same frozen HEF,
thresholds and tracker configuration. These Pi measurements used the tracker revision preceding PR #27.
The later Pi comparison changed only the tracker in a copy of that pipeline. Its results are in [the hardware comparison](docs/PI_MAIN_MOTION_AB.md).

Historical cloud A/B/C scores (pooled0.721/0.633/0.633) used cached CameraMotion
transforms, i.e. correction **on**. `eval_cloud.py` still uses those transforms;
`eval_idlayer.py` now defaults off, so add `--camera-correction on` when comparing
that evaluator with the frozen cloud report. Do not mix current off-default scores
with that earlier on-mode ablation.

Hailo calibration count fix and separate 500-entry run: [scripts/hailo/run_cal500_colab.py](scripts/hailo/run_cal500_colab.py); CLI-to-SDK regression checks: [tests/test_hailo_compile.py](tests/test_hailo_compile.py). Controlled float-ONNX/HEF accuracy comparison is recorded in docs/RESULTS.md.

## Kalman and assignment audit

[Measured synthetic audit](docs/KALMAN_HUNGARIAN_AUDIT.md), [per-run results](docs/kalman_hungarian_results.json), [reproducer](scripts/bench_kalman_hungarian.py), [independent tests](tests/test_kalman_hungarian.py), and [task scope](tasks/kalman-hungarian-audit.md). The audit itself leaves tracker defaults unchanged; real-video accuracy remains a separate validation.

The [crossing follow-up](docs/CROSSING_MOTION.md) adds a soft preference for reliable
recent speed and direction when active tracks compete for measurements. See the
[paired results](docs/crossing_motion_results.json), [comparison runner](scripts/bench_crossing_motion.py),
[regression tests](tests/test_motion_history.py), and [task](tasks/crossing-motion.md).
The preference is off by default. The [Pi comparison](docs/PI_MAIN_MOTION_AB.md)
records how both settings performed on the same three recordings. The synthetic
comparison runner explicitly enables the experimental setting.

The completed 500-entry Hailo variant runs on existing Pi runtime 4.23. With the
[async pipeline](https://github.com/Tahaa00/primesol-drone-tracking/pull/23), fixed
camera correction OFF and CNN/cloud OFF, its three-video pooled IDF1 is 0.800330
(64-entry model: 0.738428), with a MOTA/medium-video tradeoff. Medium throughput is
39.84 FPS including 720p radar encoding. Both models are retained; checksums and
full paired results are in [scripts/hailo/HANDOFF.md](scripts/hailo/HANDOFF.md).

Actual paired F3 filter results: [docs/CNN_PI_AB.md](docs/CNN_PI_AB.md). Six fixed-threshold Pi runs compare both retained HEFs with their own CNN-off baselines; among those fixed Pi configurations, the selected global choice is the500-entry HEF with CNN off. Measurements use the report's pinned staged tracker, not the later main-branch motion-history implementation. Scope: [tasks/cnn-pi-ab.md](tasks/cnn-pi-ab.md).

Actual cal500 tracker-only adoption gate: [docs/PI_MAIN_MOTION_AB.md](docs/PI_MAIN_MOTION_AB.md). A separately copied runtime changes only the tracker module; fixed motion0 restores the old Pi MOT bytes, while default2 lowers pooled IDF1 despite one fewer switch. This is separate from both the832px cached check and final current-main runtime validation. Scope: [tasks/pi-main-motion-ab.md](tasks/pi-main-motion-ab.md).

Runtime failure handling and regression scope: [tasks/pi-runtime-fixes.md](tasks/pi-runtime-fixes.md).
Async Hailo cleanup retains submitted jobs, buffers and native contexts when a
completion fence fails. The original inference exception carries cleanup notes;
new streams and detector opens are blocked until retained jobs can be fenced.
Retry `close()` on the detector after late completion. Retention is bounded by
the configured slots (at most16 per already-open detector); an unresolved fence
is **not** a successful release. Initial cleanup shares a10-second fence budget,
attempts shutdown once, then shares a1-second post-shutdown fence budget; retries
only poll for50ms. HailoRT4.23 shutdown can additionally wait up to10seconds, and
these bounds depend on the native SDK honoring its timeouts. No forced device
reset is attempted. Official implementation references:
[Python wait](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/bindings/python/src/infer_model_api.cpp),
[native shutdown](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/src/net_flow/pipeline/infer_model.cpp).

Optional FFmpeg decoding keeps only the last16KiB of stderr, drains it alongside
frames and reports at most2000 diagnostic bytes. A frame has one10-second read
deadline rather than extending the timeout for every arriving chunk. Teardown
closes stdout before terminate, waits3seconds, then attempts kill and waits another
3seconds; the stderr reader has a bounded stop and preserves the original error.
Modern FFmpeg uses `-fps_mode passthrough`. OpenCV remains the default decoder;
no model preprocessing, inference scores or tracking parameters change here.

Final integrated actual-Pi evidence: [PI_INTEGRATED_VALIDATION.md](docs/PI_INTEGRATED_VALIDATION.md). Exact-main9ea all-three inference preserves the selected MOT bytes; full hard720 backup records at36.809FPS. The paired [one-frame CNN report](docs/CNN_F1_PI_AB.md) records why CNN remains off. Scope: [final validation task](tasks/pi-final-validation.md).

- [Re-entry appearance experiment](docs/REENTRY_APPEARANCE.md): rejected deployment candidates, grouped validation and opt-in runtime. Round 2 adds 29 cal500 configs, lazy tie-only inference, weak LOST revival and conditional size gating; both LOGO directions retain baseline.
- Re-entry implementation: [appearance runtime](src/primesol/appearance.py), [export](scripts/export_reentry_appearance.py), [cached experiment](scripts/eval_reentry_appearance.py), [frozen config](configs/reentry_appearance.json), [tests](tests/test_reentry_appearance.py), [task](tasks/reentry-recovery.md).

Offline experiments can call the Python function `run_pipeline(..., dump_detections=path)`
to save finite-clip tracker inputs for replay with `scripts/eval_idlayer.py`.

Return diagnosis: [scripts/diagnose_reentries.py](scripts/diagnose_reentries.py)
uses `--cache-dir`, `--videos`, `--predictions` and `--out diagnosis.csv`; optional
`--debug-log evidence.json` records real confirmation costs and observations.
It checks the recovered boxes and IDs against the supplied predictions. Historical six-column files retain the original byte check. It uses camera
correction off, default tracker settings and the standard 15/30/60-frame, IoU0.5
event protocol; it performs no tuning.
Task: [tasks/reentry-cal500-cache.md](tasks/reentry-cal500-cache.md).
Coverage: [tests/test_reentry_diagnosis.py](tests/test_reentry_diagnosis.py) and
[tests/test_pipeline.py](tests/test_pipeline.py).

Run1 preparation: [CPU Colab compiler notebook](notebooks/compile_hailo_334_run1.ipynb), [task](tasks/run1-hailo.md), and saved BoT-SORT practice scoring in [RESULTS](docs/RESULTS.md). Actual run-1 Pi benchmark, cache replay and return diagnosis are complete; [RESULTS](docs/RESULTS.md) compares it with the retained cal500 deployment.
Oracle detector ceiling (analysis only; reused practice data, not blind):
[report summary](docs/ORACLE_TEST.md), [GT cache generator](scripts/oracle_detections.py),
[study runner](scripts/eval_oracle.py), [tests](tests/test_oracle_detections.py),
[task](tasks/oracle-detector-test.md), [handoff](.agent/codex-report.md).

Opt-in size-gate experiment: [task and scope](tasks/fix-sizegate.md),
[offline evaluation runner](scripts/eval_sizegate.py), [focused tests](tests/test_sizegate.py).
Use `reentry_size_gate_mode="growing"` with explicit `reentry_gate_growth` and
`reentry_size_gate_max`; `fixed` preserves the deployed gate. Evidence is recorded
in [RESULTS](docs/RESULTS.md); generated evidence stays under `.agent/out/`.
Opt-in continuity experiment: `TrackerConfig(continuity="on")` prioritizes missed active IDs over tentatives inside physical match gates, widens active Mahalanobis gates up to twice the base gate, and allows stale active IDs into joint reuse. Defaults remain `continuity="off"`; `continuity_reuse_frames=2` counts completed missed frames (strictly greater for reuse), and `continuity_gate_growth=0.5` adds a fraction of the base gate per completed missed frame. Task: [continuity](tasks/fix-continuity.md); tests: [test_continuity.py](tests/test_continuity.py); offline evaluator: [eval_continuity.py](scripts/eval_continuity.py); evidence: `.agent/out/eval/report.md`, handoff: `.agent/summary.md`.
Opt-in birth guard (default OFF; KEEP OFF after reused-practice scoring):
[tracker](src/primesol/skytrack.py), [behavioral and byte-regression tests](tests/test_birth_guard.py),
[task](tasks/fix-birthguard.md), [handoff](.agent/summary.md), [full evidence](.agent/out/report.md).

Combined optional tracker controls: [summary/default verdict](docs/TRACKER_FIXES.md), [reproducible evaluator](scripts/eval_tracker_fixes.py), [size-gate regression coverage](tests/test_sizegate.py). All three remain OFF.

Run1 confidence diagnosis and exact fresh-recompile procedure: [report](docs/RUN1_HEF_DIAGNOSIS.md), [task](tasks/run1-fix.md). Compiler now preserves the full sigmoid range of resolved single-class heads; a rebuilt HEF and recovery validation are still required.

- `scripts/hailo/capture_score_calibration.py`, `scripts/hailo/fit_score_calibration.py`, `configs/run1_score_calibration.json`: optional HEF-bound train-calibration score remap; `tests/test_score_calibration_fit.py` covers fitting.
- `notebooks/compile_hailo_334_run1_range01.ipynb`: private-repo-safe uploaded/checksummed compiler, fresh ONNX range01 optimization and Drive/browser HEF export; old run1 notebook preserved.


Calibrated-cache frame diagnosis: [diagnose_frames.py](scripts/diagnose_frames.py) accepts `--pred MOT --gt GT --out DIR` and writes temporal events, per-frame/GT-ID FN/switch/fragment coverage and motmetrics global IDF1 assignment. [eval_motion_bridge.py](scripts/eval_motion_bridge.py) reproduces the eight-config grid and conservative LOVO with `--cache-dir CACHE --videos VIDEOS --out DIR`; optional `--baseline-pred FROZEN` compares the baseline boxes and IDs with the saved reference. Unlabelled checks use `--extra-cache-dir CACHE`; raw extra scores additionally require `--score-calibration JSON --hef HEF` (remapped copies are written under output).

Short fast-motion fragment recovery is opt-in through `eval_idlayer.py --config configs/reentry_motion_bridge.json` ([config](configs/reentry_motion_bridge.json)); default OFF. The live pipeline accepts `--motion-bridge {on,off}` (default `off`), recorded in its returned Python summary. [Tests](tests/test_motion_bridge.py), [diagnostic tests](tests/test_diagnose_frames.py), [selection tests](tests/test_eval_motion_bridge.py), [task](tasks/p90-medium.md), [report](.agent/report.md); measured results/LOVO limits in [RESULTS](docs/RESULTS.md). Easy/hard and four extra cache outputs stay identical; Actual paired Pi evidence: [follow-up report](.agent/report2.md); independent labelled validation remains open.

Easy fast-flight identity diagnosis: [evidence and every fragment](docs/EASY_IDENTITY.md), [paired replay/LOVO helper](scripts/eval_easy_identity.py), [opt-in config](configs/reentry_easy.json), [flag tests](tests/test_easy_identity.py), [task](tasks/p90-easy.md). `active_velocity_evidence` defaults OFF; combine with motion bridge via the config. Medium/hard and four extra MOTs remain byte-identical in this cache study; independent validation remains open.
Output support confirmation is opt-in via `eval_idlayer.py --config configs/reentry_output_support.json` ([config](configs/reentry_output_support.json)). It combines motion bridge with `output_min_support_s: 0.75`: buffer measured outputs until an ID has `ceil(seconds * fps)` samples, release those original boxes, and suppress IDs that expire sooner. This adds initial output delay and can hide brief real sightings; it does not change matching or emit predicted boxes. Zero disables support buffering. [Evaluation and LOVO](scripts/eval_hard_output.py), [tests](tests/test_output_support.py), [task](tasks/p90-hard.md), and [results](docs/RESULTS.md). The evaluator sorts delayed MOT rows.

Combined opt-in configuration: [p90_combo.json](configs/p90_combo.json). Pipeline flags beside `--motion-bridge on`: `--active-velocity-evidence on --output-min-support-s 0.75`; defaults remain `off` and `0`. The video pipeline records when the final decision for each frame becomes available and writes the rows in frame order. At EOF it resolves boxes still waiting for confirmation. Brief sightings may be suppressed. [Combined results and LOVO](docs/RESULTS.md).


### Strict causal realtime output

Use [configs/realtime.json](configs/realtime.json): `--realtime on --motion-bridge on --active-velocity-evidence on --output-min-support-frames 0 --output-min-support-s 0`.
For the causal per-ID CNN trust gate ([configs/realtime_cnn.json](configs/realtime_cnn.json)), add `--cnn-model "$CNN_ONNX" --cnn-trust-gate 0.96` (requires `--realtime on`; independent of the per-detection `--cnn` threshold filter).
The default remains `--realtime off`, preserving the delayed combo above.
With realtime on, each processed frame is appended and flushed directly to `detection.txt`, including empty frames. Tentative ID observations and unconfirmed support observations are suppressed forever; confirmation never releases earlier rows, and EOF never changes the completed prefix. Re-entry assigns an old ID only to current and subsequent observations. A failed realtime run leaves a visible partial prefix; it has no atomic EOF publication or automatic recovery.

`--output-min-support-frames N` (default 0, realtime only) counts measured observations with an assigned active ID, starting at identity confirmation. `--output-min-support-s S` (default 0) counts the same samples divided by source FPS; with realtime on it suppresses rows instead of buffering them. Both gates must pass if both are nonzero. N=0 and N=1 are equivalent. Missing/predicted and tentative observations add no support; a reused ID keeps its accumulated support until it expires. The existing 0.10-second tentative ID confirmation remains: it suppresses early observations without delaying a frame's result.

Realtime defaults to one Hailo async slot; normal mode still defaults to four. `--hailo-sync` is serial. One slot and sync write frame t before reading t+1; explicit `--hailo-inflight 4` is a queue-depth reference that reads ahead but never uses future observations for frame t's decision. Receipt timestamps are sampled after decoding, before inference queueing; answer timestamps include result formatting, immediately before append/flush (not disk persistence). Select the fastest measured Pi setting after comparing receipt-to-answer latency and throughput.

Apple M3 Pro CPU replay of the calibrated Pi practice caches: selected realtime IDF1 0.882213 versus delayed combo 0.891092. Gate-only LOVO (motion controls fixed on) is 0.880394; full-grid LOVO is 0.808975. These are reused-practice diagnostics, not blind validation. [Results](docs/RESULTS.md), [full sweep and audit](.agent/realtime_report.md).

- [eval_realtime.py](scripts/eval_realtime.py): calibrated in-memory replay, frame/seconds gates, motion toggles, tentative-ID diagnostic, LOVO, production writer and CPU timing; `--start`/`--stop` split the foreground grid into bounded batches.
- [latency_report.py](scripts/latency_report.py): `python scripts/latency_report.py clip1/detection.txt clip2/detection.txt`; validates eight finite columns, one timestamp pair per frame, ordered contiguous frames from 1, and ordered receipt/answer times. Reports per-video and frame-weighted pooled p50/p95/max ms and receipt FPS. FPS uses `(frames-1)/(last_receipt-first_receipt)`; pooling sums within-video intervals and spans, excluding gaps between videos. A single-frame FPS is unavailable.
- [Pi measurement script](scripts/pi/measure_realtime.sh): after redeployment, set `VIDEOS` to the root containing practice `clip/video.mp4` files and run `bash scripts/pi/measure_realtime.sh`. Resolves `~/primesol/run-video` to its release, uses that release's venv/model/calibration and the shared lock, and makes fresh output folders for inflight 1, sync and inflight 4. `RELEASE` can override the launcher; `OUT_ROOT` can override the parent measurement directory. Pi execution is pending.
- [Causality tests](tests/test_realtime.py), [latency tests](tests/test_latency_report.py), [task](tasks/realtime-zero-lookahead.md). No new dependencies, models or training.

## Live demo app (upload a video, run on the Pi)
```bash
python3 -m venv .venv-demo && .venv-demo/bin/pip install -r requirements-demo.txt
scripts/demo_app.sh   # opens http://127.0.0.1:8501
```
Needs SSH key login to the Pi (`PRIMESOL_PI_HOST`, default `hacker2@hacker2.local`). Runs are kept in `demo_app_runs/`.
