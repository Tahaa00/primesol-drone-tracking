# Run1 HEF confidence diagnosis — 2026-11-21

The quantized run1 artifact produces useful boxes with badly depressed confidence. The deployed tracker's fixed `hi=birth=0.5` and confirmation logic consequently discard many observations. The reported detection F1 **0.477037 scores emitted tracking boxes**, not the raw detector cache. This is not evidence that half of the raw boxes vanished. Keep cal500 deployed until a rebuilt artifact passes the same tests. Practice clips were tuned on; these results are not blind.

## Matched evidence

Apple M3 Pro CPU, ONNX Runtime 1.32.0: 20 deterministic frames per clip, `linspace(1, n_frames, 20, dtype=int)`, 60 total. OpenCV 5.1.0 supplies the repository's actual `prepare_rgb(frame, (1024,576))`; transpose to NCHW float32 and divide by 255 once for ONNX. Decode its single-class xywh output with score 0.05, IoU 0.6, maximum 50, restoring source coordinates with the runtime geometry. Compare to the same frame numbers in the Pi and supplied case2 caches. Matching uses one-to-one IoU >=0.5 against GT, with raw GT/cache coordinates used consistently.

| Source / hardware | Raw F1 at 0.05 | TP / FP / FN at 0.05 | TP at 0.5 |
|---|---:|---|---:|
| Rectangular ONNX / Apple M3 Pro CPU | .911392 | 72 / 8 / 6 | 70 |
| HEF cache / Raspberry Pi 5 + Hailo-8 | .928105 | 71 / 4 / 7 | 5 |
| Supplied PyTorch cache / NVIDIA A100-SXM4-80GB | .935065 | 72 / 4 / 6 | 70 |

The supplied x86 summary says Linux x86_64, but its cache manifest identifies the detector device as A100 and Ultralytics 8.3.253, `imgsz=1024`, confidence .1. These are reference boxes, not a controlled HEF benchmark. At a common .1 cutoff the matched ONNX/Pi/cache F1 values are .935065/.945946/.935065. There are 75 ONNX/Pi box pairs with median IoU .939443; median paired score changes .819878 to .348907. Easy frame1 is .842881 ONNX, .838585 reference, .388070 HEF, with essentially the same box. The HEF repeatedly emits .388070 on other easy frames.

Across all original Pi cache frames, raw score-.05 detections give 3082 TP, 201 FP, 513 FN (F1 .896191); only **238** true positives reach .5. The reference PyTorch cache has 3002 TP at .5. These calculations count observations, never assume a number of drones, and are distinct from MOT scoring.

## Excluded mismatches

- Runtime reads actual HEF metadata: NHWC 576x1024x3, one class, by-class NMS; it supplies contiguous RGB uint8. All practice clips are 1920x1080, so the target is an exact aspect-preserving resize with no added padding. Centered letterbox elsewhere uses pad114 and the same rounded dimensions.
- All 500 calibration JPEGs decode at 576x1024. The compiler's calibration array is byte-identical to decoding them as RGB: uint8, range0..255, no extra resizing/padding effect and no host normalization. The saved model script/HAR contains exactly one zero-mean /255 normalization, matching ONNX.
- Actual saved NMS config: classes1, no background removal, dimensions[576,1024], regression16, strides8/16/32, score.05, IoU.6, maximum50. Class heads are conv42/53/63; regression heads conv41/52/62. The compiler log explicitly selects **CPU NMS**, not on-chip NMS. Runtime preserves float scores and reads y1,x1,y2,x2,score; it applies no extra sigmoid, class multiplication or score scaling.
- Under the shared Pi lock, synchronous inference on the exact 60 Mac-prepared RGB tensors saved raw outputs. The first native row's score is .388070 and the decoded score remains .388070. Thus Python decode/async ordering cannot explain that drop. Mac-prepared pixels differ slightly from the earlier Pi OpenCV decode, so these runs are not claimed byte-identical. Raw inputs, outputs and per-frame boxes/scores are retained externally.

## Compiler evidence and required fresh rebuild

The actual [compile log](https://drive.google.com/file/d/1yYtJ4yqWtpSXUEKU5JUhKOQnlUDko-MA/view) confirms all500 calibration entries and `optimization_level=0, compression_level=0`; bias correction, Adaround and quantization-aware fine tuning were skipped. The [quantized HAR](https://drive.google.com/file/d/1KlownumS4D3qVqD8ru8GrpJ2-peoi_10/view) confirms a8_w8_a8 sigmoid class heads. Their stored output ranges already reach .886483/.907870/.863407: this is **not proof that an output-range bound alone caused the score loss**. The exact internal quantization/SDK layer responsible has not been isolated. What is measured is the large confidence error after conversion, before Python decode, despite good localization.

The compiler now adds Hailo's documented few-class range constraint after the three sigmoid commands and before NMS:

```text
quantization_param([conv42, conv53, conv63], force_range_out=[0.0, 1.0])
```

The names come from the resolved classification outputs, not fixed node numbers. Regression logits are left unconstrained. Primary guidance: [Hailo's range workaround](https://community.hailo.ai/t/error-encountered-during-onnx-to-hef-converstion/2082/7); [Hailo's few-class/optimization recommendations](https://community.hailo.ai/t/yolov8-convert-to-hef/17686/2). Preserve this export's /255 normalization and sigmoid commands; do not copy the second post's unrelated normalization example.

**First controlled recompile:** use the patched `scripts/hailo/compile_hef.py` from `task/run1-fix`, SHA256 `b73cc92453c3f6a157e9104b6c4b0448fd9b1570677cdd6f6eaa2b504ae0b707`, DFC3.34 on x86 Linux. Put the existing ONNX and calib directory in the working directory, then run:

```bash
python scripts/hailo/compile_hef.py \
  --onnx best_576x1024.onnx --calib-dir calib \
  --out-dir runs/hailo/run1_range01 --height 576 --width 1024 \
  --score-thr 0.05 --iou-thr 0.6 --max-det 50 --calib-size 500 \
  --opt-level 0 --compression 0 --fast-compile
```

This keeps the original CPU flags and isolates the range constraint. It must **optimize afresh from ONNX or the original parsed HAR, then compile**. Recompiling the old quantized HAR cannot apply this change. Use a new output directory and preserve both existing HEFs. The old run1 notebook pins an older compiler URL/checksum: do not rerun it unchanged or use its resume path. Run the patched CLI above after installing DFC with the existing bootstrap.

No DFC execution or new HEF was produced here. This is a supported compiler mitigation, **not a demonstrated accuracy repair**. Verify the generated ALLS, selected500/completed500 calibration log, and quantized-HAR ranges. First check the same60 Pi frames and score distribution without changing tracker thresholds, then all three full clips with the offline Python replay archive option (`dump_detections`). If range-only remains poor, separately re-optimize using `--opt-level 2 --compression 0` on a compatible GPU x86 Linux DFC environment, ensuring the log does not downgrade to0. Keep the same RGB/calibration/geometry; use representative train-only calibration if more examples are needed, not practice GT. Do not claim level0 alone was causal: old working cal500 also used level0.

## Full existing-HEF rerun and verification

Raspberry Pi5/Hailo8, HailoRT4.23: publication-branch runtime defaults, four async slots, OpenCV, camera/CNN/cloud off, with `--dump-detections`; the compiler-only change cannot modify an already compiled HEF. All three MOT files are byte-identical to PR41's frozen3aa4d05 results despite inherited tracker changes. Current all-source tests: Apple M3 Pro CPU, 599 passed,7 skipped. The added test covers renamed rectangular class heads and excludes regression heads from the range command; DFC parser/runtime validation of the new command is pending the authorized external compile.

| Existing HEF / clip | E2E FPS | IDF1 | MOTA | IDsw | IDs | MOT det F1 | Returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| run1 / easy | 83.645 | .718431 | .559509 | 0 | 2 | .718431 | 0/1 |
| run1 / medium | 88.630 | .399173 | .249354 | 0 | 1 | .399173 | 0/1 |
| run1 / hard | 77.041 | .251309 | .235793 | 2 | 2 | .383407 | 0/9 |
| run1 / pooled | 81.215 | .407619 | .312100 | 2 | 5 | .477037 | 0/11 |
| historical cal500 / pooled | 78.856 | .800330 | .749374 | 9 | 12 | .877338 | 4/11 |
| supplied case2 BoT-SORT / pooled | not measured | .509 | .806 | 25 | not measured | .900 | 0/11 |

Cal500 is the historical Pi5/Hailo8/4.23 baseline, not a fresh inference run here. The case2 row uses supplied Linux x86_64 tracking results/A100 detector cache and different tracker controls. Neither is evidence of recovery from the compiler change. The fresh run processed2599 video frames; GT scoring covers2595. mAP@50 and independent generalization are not measured.

External evidence bundle: `diagnosis_c/` contains deterministic frame lists, per-frame boxes/scores, original ONNX tensors, raw RGB60 inputs, raw Pi outputs, pooled/full raw counts, calibration checks, actual compile log/HAR and head quantization parameters. `pi/cache_run1_fix/` contains READY/manifest and all three fresh caches; sibling `capture_run1_fix/`, `scored_run1_fix/`, `case2_fix/`, `manifest_run1_fix.json` and `final_c_state.txt` retain outputs, timing, returns, hashes and final device state. The HEF SHA256 is `eb779871650d6dd7a5918d4397057c604c9ff9ab61d9db64ff04c6315ac555c5`. All artifacts stay outside git. Pi left idle, powered on, shared lock free. Existing Ultralytics export remains AGPL-3.0; no new library/model/dataset is added to the repo.
