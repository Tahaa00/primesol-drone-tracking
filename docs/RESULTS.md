# RESULTS

Every number names its hardware. FPS is **end-to-end** for full runs (decode → detect → track → MOT write); chip-only and infer-only rates are labeled separately.

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-21 | Single-file submission, three full practice replays | Apple Silicon CPU, macOS arm64 | replay only | — | — | — | — | Each sequence gained exactly one file, `detection.txt`. All 3,310 rows had eight fields. Every box, ID and empty-frame marker matched the previous Pi run across 2,599 frames. Both output streams were silent. |
| 2026-11-21 | Timed detection.txt, three practice videos replayed from calibrated run1 caches with the archived combo settings | Apple Silicon CPU, macOS arm64 | replay only | — | 0.891092 | 0.825313 | 3 | 2,599 frames, 3,062 boxes, 248 empty frames. Every box and ID matches the archived Pi results. Timestamps measure this replay. |
| 2026-11-21 | Case 2 BoT-SORT, quick-test YOLOv8s `5777c531e532`, 832, conf 0.10, three practice clips | Windows, Intel Core i5-1145G7 CPU | not measured | not measured | 0.477 | 0.573 | 50 | Same ID on 1/11 labeled returns, detection F1 0.791. |
| 2026-11-21 | Case 2 SkyTracker camera correction off, quick-test YOLOv8s `5777c531e532`, 832, conf 0.10, three practice clips | Windows, Intel Core i5-1145G7 CPU | not measured | not measured | 0.684 | 0.734 | 11 | Same ID on 5/11 labeled returns, detection F1 0.861. |
| 2026-11-21 | Case 2 SkyTracker camera correction on, quick-test YOLOv8s `5777c531e532`, 832, conf 0.10, three practice clips | Windows, Intel Core i5-1145G7 CPU | not measured | not measured | 0.728 | 0.731 | 10 | Same ID on 6/11 labeled returns, detection F1 0.859. |
| 2026-11-21 | Case 2 BoT-SORT, eight identical-drone synthetic clips with labeled boxes as detections | Windows, Intel Core i5-1145G7 CPU | not measured | not measured | 0.721 | 0.936 | 40 | Same ID on 0/21 labeled returns, detection F1 0.969. |
| 2026-11-21 | Case 2 SkyTracker camera correction off, same synthetic boxes | Windows, Intel Core i5-1145G7 CPU | not measured | not measured | 0.899 | 0.969 | 14 | Same ID on 10/21 labeled returns, detection F1 0.985. |
| 2026-11-21 | Cloud integration A: SkyTracker defaults, no cloud, 3 practice caches / 2,599 frames | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.720636 | 0.781085 | 4 | 9 IDs; reuses correct/total 7/19 (7 GT unknown); tracker mean/p95 0.164/0.238 ms/frame. |
| 2026-11-21 | Cloud integration B: same + global lambda 1, no PD maps | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.633149 | 0.779416 | 10 | 20 IDs; reuses 4/8 (4 unknown); tracker+cloud mean/p95 0.433/0.895 ms/frame. Worse than A. |
| 2026-11-21 | Cloud integration C: same + global lambda 1, aligned texture PD maps | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.633149 | 0.779416 | 10 | 18 IDs; reuses 4/10 (6 unknown); tracker+cloud mean/p95 0.429/0.788 ms/frame. Worse than A; conditional lambda search not run. |
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |
| 2026-11-21 | Pi benchmark host validation: py_compile; 27 pytest checks passed; synthetic-video/fake-device pipeline smoke passed | Mac arm64, Python 3.13 (no Hailo device) | not measured | not measured | not measured | not measured | not measured | Includes 3 NumPy tracker tests; fake-device checks are correctness only, not Pi performance. ffmpeg binary unavailable locally. |
| 2026-11-21 | Async benchmark host validation: 44 pytest checks passed, 4 ffmpeg checks skipped; Python 3.13 py_compile passed | Mac arm64, Python 3.13.15; fake Hailo device | not measured | not measured | not measured | not measured | not measured | Ordered delivery at inflight 1/4/8; pool reuse, callback error/deadline, thread/process OpenCV video, EOF, early shutdown, sync and CLI configuration checked. No ffmpeg binary or real device locally. |
| 2026-11-21 | Stock yolov8s_h8.hef, 640×640; hailortcli chip-only baseline (reported by Taha) | Raspberry Pi 5 + Hailo-8, HailoRT 4.23 | not measured | not measured | not measured | not measured | not measured | Chip-only 310 FPS / 6.66 ms, as reported; timing scopes not independently verified. |
| 2026-11-21 | Stock yolov8s_h8.hef; sync InferVStreams infer-only baseline (reported by Taha) | Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13 | not measured | not measured | not measured | not measured | not measured | Infer-only 99.8 FPS; p50 9.8 ms. |
| 2026-11-21 | Stock yolov8s_h8.hef; sync full + ffmpeg decode-scale baseline (reported by Taha) | Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13 | 72.3 | not measured | not measured | not measured | not measured | Latency p50/p95 13.2/38.2 ms; mean decode/infer/postproc/track 13.4/11.0/0.55/1.25 ms; decode alone 5.6 ms. No draw. |
| 2026-11-21 | Stock yolov8s_h8.hef; async InferModel infer-only, inflight 1/2/4/8 | Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13 | not measured | not measured | not measured | not measured | not measured | Infer-only 95.4 / 195.7 / 302.9 / 307.2 FPS; p50 9.9 / 10.2 / 13.2 / 25.8 ms (sync 93.9 FPS). Excludes NMS conversion. |
| 2026-11-21 | Stock yolov8s_h8.hef; async full, ffmpeg decode-scale, inflight 2 | Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13 | 124.5 | not measured | not measured | not measured | not measured | p50/p95 21.7/26.8 ms; CPU ~250% of 400%. 1080p practice clip, 683 measured frames. COCO model, not drone. |
| 2026-11-21 | Stock yolov8s_h8.hef; async full, ffmpeg decode-scale, inflight 4 | Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13 | 135.9 | not measured | not measured | not measured | not measured | p50/p95 31.1/40.5 ms; CPU ~295% of 400% (CPU-bound). inflight 8: 133.0 FPS, p50 60 ms. --decode-proc 1–3% slower. |

- 2026-11-21: Compiler validation on Mac arm64, Python 3.10.20: 35 tests passed (repository tests plus 8 temporary compiler checks, including SDK stubs); syntax also checked with Python 3.14.6. No DFC execution, HEF validation, device FPS, mAP@50, IDF1, MOTA or ID-switch measurements. NMS default engine unverified.

- 2026-11-21 continuation: Raspberry Pi 5 + Hailo-8, firmware/HailoRT 4.23, Python 3.13.5, stock COCO YOLOv8s 640×640, async inflight 2, ffmpeg decode-scale, placeholder tracker: 683 measured frames after 30 warmup, 124.61 FPS end-to-end; latency p50/p95/max 21.71/26.40/33.38 ms. 637 six-column MOT rows, no errors. Script checksums matched branch. Custom drone HEF and full CNN/ID-layer performance remain unmeasured; missing DFC 3.33 wheel and x86 compiler session prevent compilation; existing 576×1024 and 736×1280 ONNX exports subsequently found and validated structurally. Evidence retained under ignored runs/pi-continuation/.
| 2026-11-21 | v8s_mac best.pt + ByteTrack (configs/bytetrack_drone.yaml), imgsz 832, conf 0.1, 3 practice videos overall | MacBook, Apple MPS | 67.5 | not measured | 0.373 | 0.658 | 51 | `scripts/baseline_eval.py`; 72 pred IDs vs 6 GT IDs; P 0.907 R 0.749 |
| 2026-11-21 | same + BoT-SORT (configs/botsort_drone.yaml), imgsz 832 | MacBook, Apple MPS | 48.0 | not measured | 0.487 | 0.724 | 36 | 63 pred IDs vs 6; P 0.879 R 0.851 |
| 2026-11-21 | same + ByteTrack, imgsz 1024 | MacBook, Apple MPS | 52.8 | not measured | 0.363 | 0.668 | 51 | 81 pred IDs vs 6; no gain over 832 |
| 2026-11-21 | ID layer on **gt boxes** (perfect detections), camera correction **on**, `backfill=True`, default `TrackerConfig` | Raspberry Pi 5 CPU (Hailo not used) | not measured (ID layer alone 100.7–113.5 fps on one core) | n/a (gt boxes) | 0.768 | 0.992 | 12 | `scripts/bench_idlayer_gt.py --camera-correction on --backfill`; CameraMotion 8.0–9.2 ms/frame mean (p95 14.5–16.5), tracker 0.70–0.79 ms; 10 pred IDs vs 6 |
| 2026-11-21 | same, camera correction **off** (identity transform; now the default) | Raspberry Pi 5 CPU (Hailo not used) | not measured (ID layer alone >1000 fps on one core) | n/a (gt boxes) | 0.872 | 0.996 | 7 | tracker 0.78–0.91 ms/frame; medium 0.999 / 0 IDSW vs 0.725 / 5 with correction; 10 pred IDs vs 6 |
| 2026-11-21 | Possibility cloud defect regressions; 10 clouds × 256 ghosts, 10 candidates/detections, mean over 200 calls | Local macOS arm64 CPU (model unavailable in sandbox), Python 3.13 | not measured | not measured | not measured | not measured | not measured | 93 tests passed; step 1.303 ms, posterior 0.177 ms, combined 1.480 ms; texture map 0.097 ms. Active-observation mass/spread agreement tested at 9.4, 18.25, 30 FPS over 24 seeds. Synthetic only; Pi runtime and real tracking quality unmeasured. |

Cloud integration details (same Darwin arm64 CPU): cached detections and camera transforms, unchanged tracker/cloud defaults, existing MOT scorer at IoU 0.5; no training or per-video tuning. Timing includes PD conversion/setter and excludes diagnostic inspection, GT matching, detector, stabilization, I/O and drawing. Baseline MOT is byte-identical to `eval_idlayer.py` on all three videos. Extra no-GT A→C: IDs 8→13, re-entries 12→7; per-video IDs 3/1/1/3→4/1/1/7 and re-entries 7/0/0/5→6/0/0/1. Counts do not measure correctness. Above 0.95 top cloud probability, fraction correct is B 2/11 and C 2/10 evaluable confirmations with lost IDs (includes new-ID choices; unknown GT excluded). Full table, decision CSV links, cost evidence and calibration: `.agent/cloud_results.md`. Hard C demo: external `demo_hard.mp4`, 1,375 frames, 1280×720 at source 30 FPS; renderer remains offline. Synthetic wrapper tests and full suite: **202 passed**, one existing pandas deprecation warning. End-to-end FPS, mAP@50 and Pi performance not measured. Keep no-cloud for the live demo.

## 2026-11-21 CNN branch-filter smoke

Hardware for every result below: Mac arm64 CPU, macOS 26.6.1, Python 3.14 (the supplied training environment). MPS is unavailable inside this sandbox. These are smoke results, not Pi/Hailo benchmarks; end-to-end tracker FPS, mAP@50, IDF1, MOTA and ID switches are not measured for this change.

- Verification: full suite **58 passed**, 5 dependency deprecation warnings. Static batch-1 and batch-16 opset-11 exports pass the ONNX checker; the 72,369-parameter model agrees with CPU ONNX scores within 0.00000006 on smoke val. Calibration is 500 balanced train patches; both runtime backends, padded batches and larger OpenCV batches are exercised.
- Mining: 200 source images per split, 3,136 train patches (784 positive / 2,352 negative), 2,992 val patches (748 / 2,244). All groups remain in their original recording split. Only 141 train / 291 val eligible hard negatives were available: 5.99% / 12.97% of selected negatives, below the requested 40% because of availability, explicitly reported in `stats.json`.
- Three-frame, one epoch: Fara smoke val AUC **0.47491**, positive recall **98.1283%**, negatives rejected **6.1497%**, threshold **0.4538846612** including the numerical margin. Negative rejection by type: hard **1.7182%**, texture **5.7882%**, flat **11.8541%**. Repeated-frame val positive recall is **96.1111%**, sequence recall **100%**; the 98% target is aggregate, not achieved in every subgroup in this smoke. One-frame ablation: AUC **0.44522**, recall **98.1283%**, negatives rejected **1.5152%**, threshold **0.4160125852**. Both operating points use Fara val only; no practice labels selected them.
- Easy practice video, first 150 frames, YOLO CPU at 832, cached detections: baseline A has 206 boxes, 199 TP, 7 FP, recall **0.9851**, precision **0.9660**, F1 **0.9755**. Three-frame B has 210 boxes, 200 TP, 10 FP, recall **0.9901**, precision **0.9524**, F1 **0.9709**; exact baseline FP removal **0%**, TP loss **0%**. One-frame B1 has the same counts and detection metrics. Lower YOLO confidence admits extra boxes; this smoke model has not improved false alarms.
- CPU CNN timing on the same cached easy-video run, including crop/alignment, inference and sigmoid across all decoded frames: three-frame mean **4.9423 ms/frame**, p95 **7.3592 ms/frame**, **3.5302 ms/patch**; one-frame mean **2.1864 ms/frame**, p95 **2.7894 ms/frame**, **1.5617 ms/patch**. These component timings exclude YOLO and are not end-to-end FPS.

Detailed grouped metrics, histories, thresholds and export hashes are in the external output directories' `model_card.json`; video counts/timings and scored boxes are in `eval/results.json`, `eval/results.md` and `scored_<video>.npz`. Full training, full practice evaluation, Pi CPU throughput, Hailo DFC compilation and quantized recall remain unmeasured.

## 2026-11-21 CNN crop speed follow-up

Hardware: user-identified Mac M3 CPU, arm64, macOS 26.6.1, Python 3.14.6, OpenCV CPU with one thread. Identical seeded 1920x1080 texture, translated older frames and interior crop sides 64/128/192/256 before and after; 10 warmups and mean of 100 calls per case with `scripts/bench_branchfilter.py --model <smoke model.onnx>`. Results below list N=1/2/4/8/16 in order; system timing varies and these are component measurements, not end-to-end tracker FPS.

- Three-frame `make_patches`, ms/box, before → after: **0.2858/0.6116/1.5925/1.5883/1.6636 → 0.1777/0.1744/0.2610/0.2086/0.2086**.
- One-frame `make_patches`, ms/box, before → after: **0.0296/0.0448/0.0984/0.0984/0.1041 → 0.0116/0.0101/0.0140/0.0125/0.0125**.
- Three-frame `BranchFilter.score`, ms/call, before → after: **1.5071/3.2096/10.2635/21.7017/42.6731 → 1.4000/2.8008/5.3967/10.1229/20.7976**. The unchanged batch-1 smoke export uses ONNX Runtime at N=1 and OpenCV DNN at larger N; these model/backend timings cannot be generalized to another export.
- Verification: **67 passed**, 5 dependency warnings, including known (7,-4) alignment, reflect-index equivalence for interior slices, low-resolution shift scaling and invalid/weak-response fallbacks. No new libraries, models or datasets introduced.
- Limits: **0.15 ms/box target not achieved** on this Mac build; complete scoring exceeds 3 ms at 4–8 boxes even on this Mac. Pi CPU ≤3 ms/frame remains unmeasured. Fara recall/false alarms after the alignment change, end-to-end FPS, mAP@50, IDF1, MOTA and ID switches are not measured.


## 2026-11-21 CNN quantized crops and confidence gating (follow-up 3)

Hardware for all measurements here: user-identified Mac M3 CPU, arm64/macOS 26.6.1, Python 3.14.6; OpenCV CPU threads=1. No new model, dataset or library introduced. End-to-end tracker FPS, mAP@50, IDF1, MOTA, ID switches and Pi/Hailo throughput are not measured.

- Identical before/after benchmark: `scripts/bench_branchfilter.py --model <batch-1 smoke ONNX> --box-sides 60 100 180`, seeded 1920×1080 texture and translated older frames, repeating that box-side mix, 100 calls after 10 warmups. N=1/2/4/8/16 below. The old continuous window sides 120/200/360 become 128/192/384. ONNX Runtime serves N=1; OpenCV DNN serves larger batches. These timings are components, not end-to-end FPS.
- Three-frame patches, mean ms/call before → after: **0.6400/2.4831/8.0827/16.8366/34.0211 → 0.1856/0.4414/1.0704/2.3031/4.7106**; ms/box: **0.6400/1.2416/2.0207/2.1046/2.1263 → 0.1856/0.2207/0.2676/0.2879/0.2944**.
- One-frame patches, mean ms/call before → after: **0.0705/0.3196/1.0538/2.1335/4.3304 → 0.0117/0.0291/0.0755/0.1664/0.3497**.
- Full three-frame score, mean ms/call before → after: **1.8430/4.6487/12.5672/24.2412/50.8438 → 1.4368/2.6809/5.3998/10.6056/22.5114**. One-frame score: **1.2592/2.3879/5.2036/10.1955/19.6008 → 1.2666/2.2458/4.3374/8.3738/16.4495**. The benchmark leaves the optional cap disabled so workloads remain comparable.
- Easy-video smoke, first 150 decoded frames, cached YOLO detections and existing one-epoch models: CNN mean/p95 ms per frame B **1.9224/2.6519**, G **0.1308/1.3769**, GG **0.0878/1.1700**, B1 **1.5382/2.1103**. Timings include crops, alignment/selection, inference and sigmoid, exclude YOLO/decode, and include empty CNN candidate sets. B/B1 scored 210 patches each; G/GG scored 10 each. All cap-hit percentages were **0%**. A: 206 boxes, 199 TP, 7 FP; each CNN rule: 210 boxes, 200 TP, 10 FP, recall **0.9901**, precision **0.9524**, F1 **0.9709**, baseline FP removal **0%**, TP loss **0%**. Smoke only: no false-alarm improvement established.
- **Gate 0.5 is a fixed design constant, not tuned on practice videos.** B/G/GG use the identical frozen three-frame Fara-val model-card threshold **0.4538846612**; B1 retains its separately trained frozen Fara-val threshold **0.4160125852**. All CNN rules cap at the highest-confidence 20 eligible boxes, NaN for unscored CNN values. G/GG bypass high-confidence boxes; GG uses global zero shift. Cap-hit percentage counts decoded frames with more than 20 CNN candidates; synthetic tests cover overflow and empty frames.
- Verification: supplied training Python full suite **84 passed**, 5 dependency warnings. Tests cover rounding cutoffs/ties, integer resize factors, local/global motion, stable cap selection, NaN placement, mining provenance and recrop preserving all non-X arrays/selection stats without weights. Reproduced the old no-GT zero-count bug before fixing it; actual three-frame no-GT CLI output now has null removal/loss counts in both per-video and overall JSON.
- Limits: changed crop geometry still needs full Fara accuracy/recall validation; no threshold was reselected. Complete Mac scoring still exceeds the earlier 3 ms/frame budget at larger box counts, and the 0.15 ms/box crop target is unmet on this mix. Old patch outputs without box/src need fresh mining once. Frozen-model easy-video outputs and detailed timings are external `results.json`/`results.md`/per-rule scored NPZ artifacts; no large outputs are added to the repo.

## ID-recovery layer: real-cache follow-up (pre-review; superseded by the post-review section below)

2026-11-21; Mac arm64 CPU, macOS 26.6.1, Python 3.13.15. Cached YOLOv8s detections (imgsz 832, conf 0.05), original cached camera transforms, final shared `TrackerConfig` defaults. Existing MOT scorer, IoU 0.5. All timings below are tracker-only, including duplicate suppression and association; end-to-end FPS, mAP@50 and Raspberry Pi performance are not measured.

| Video | Run | IDF1 | MOTA | IDSW | predIDs/GT | DetF1 | Tracker ms/frame mean / p95 |
|---|---|---:|---:|---:|---:|---:|---|
| Easy | Final defaults | 0.977 | 0.955 | 0 | 2/2 | 0.977 | 0.097 / 0.120 |
| Medium | Final defaults | 0.646 | 0.908 | 1 | 3/2 | 0.955 | 0.090 / 0.130 |
| Hard | Final defaults | 0.687 | 0.667 | 1 | 4/2 | 0.829 | 0.117 / 0.171 |
| OVERALL | Final defaults | 0.743 | 0.784 | 2 | 9/6 | 0.890 | 0.106 / 0.161 |

Easy/Medium/Hard are the corresponding practice sequence suffixes. Overall covers 2,599 frames and 6 sequence-scoped GT IDs. Cached stabilization: 2.070 ms/frame mean / 3.338 p95 on the cache writer's Mac CPU, excluded from tracker latency.

Same-hardware untuned v0 replay: IDF1 0.586, MOTA 0.738, 27 ID switches, 21 predicted IDs, DetF1 0.873, 0.098/0.153 ms/frame mean/p95. Saved BoT-SORT baseline above (MacBook, Apple MPS, conf 0.1): IDF1 0.487, MOTA 0.724, 36 IDSW, 63 IDs, DetF1 0.865, 48.0 end-to-end FPS; baseline tracker-only latency is not measured. Complete-pipeline comparison uses different detector score cutoffs.

Generic fixes: suppress duplicate boxes, require birth-score confirmation evidence, share assignment across existing active/tentative tracks, and apply the existing physical speed bound to LOST extrapolation and motion cost. Exactly three knobs evaluated: `detection_iou_gate=0.5` (new image-box IoU gate); `process_noise_boxes_s=24` (from 6 box lengths/s^1.5); `lost_growth_boxes_s=3` (from 0.9 box lengths/s). No video-specific settings, fixed drone count or frame-rate constants.

Same Mac arm64 CPU, four extra no-GT caches: IDs 15 → 8; re-entries 20 → 12; frames with output 6,421 → 6,413; final tracker 0.071/0.093 ms/frame mean/p95. Per-video ID counts 6/1/1/7 → 3/1/1/3, re-entries 9/0/0/11 → 7/0/0/5. No count/churn increase; correctness is not measurable without GT, and 8 fewer output frames is a measured coverage loss.

Same Mac arm64 CPU: 10 stationary synthetic drones, 30 fps, 300 warm-up + 3,000 timed frames: 0.341 ms/frame mean / 0.357 p95. Final `python3 -m pytest -q` (Ultralytics 8.3.253, the previously validated release): **105 passed**, including unchanged existing tests and new lifecycle/duplicate/confirmation/velocity regressions at 9.4, 18.25 and 30 fps.

Full baseline/v0/final per-video comparison, diagnosis and ablations: `.agent/idlayer_results.md` (ignored local handoff artifact); raw replays: `.agent/out/`. Reproduce with `python3 scripts/eval_idlayer.py --cache-dir <practice-cache> --videos <practice-root> --out <out>`; extra caches use `--no-gt --cache-dir <extra-cache> --out <out>`. Final defaults need no override.

Honest limits: 9 predicted IDs still exceed 6 GT IDs; medium/hard each retain one switch, hard retains persistent false detections, and overall fragmentations are 59 versus v0's 58. Close overlapping drones may be suppressed by NMS. Appearance/belief-grid terms are interfaces only, `pd_map=None`; live end-to-end and Pi validation remain pending.

## Three-knob leave-one-video-out check — 2026-11-21 (pre-review code)


Hardware: Darwin 25.6.0 arm64 CPU; Python 3.13.15.

Runtime: 76.712 s; 96 configurations × 3 videos = 288 replays; 2599 source frames per configuration.

Cached detections/transforms only; no inference or stabilization. Runtime includes cache I/O, tracker replay, temporary MOT writing and scoring; end-to-end FPS and mAP@50 are not measured.

Knob order: detection_iou_gate / process_noise_boxes_s / lost_growth_boxes_s. Final: 0.5/24/3; untuned: 1/6/0.9. All other knobs use TrackerConfig defaults.

Grid: IoU {0.3,0.4,0.5,0.6,0.7,1.0} × process noise {6,12,24,48} × lost growth {0.9,1.5,3,6}.

Selection uses unrounded, equal-video mean IDF1 on training videos only; ties use fewer summed IDSW, then shortest Euclidean distance to final in grid-index units, then lexicographic knob order. Metrics use the existing primesol.evaluation scorer at IoU 0.5.

## Leave-one-video-out

Each metric cell is IDF1 / IDSW / predIDs / MOTA. Mean rows average each column equally over videos; they are not pooled MOT scores.

| Held-out video | Chosen knobs | Training mean IDF1 | Held-out chosen | Shared final | Untuned |
|---|---|---:|---|---|---|
| final_test_sample_2_PXL_20261113_155046638_easy | 0.5/48/6 | 0.793527 | 0.976832 / 0 / 2 / 0.954601 | 0.976832 / 0 / 2 / 0.954601 | 0.661607 / 6 / 5 / 0.927607 |
| final_test_sample_PXL_20261113_155046638_medium | 0.3/24/3 | 0.902456 | 0.565722 / 2 / 4 / 0.901809 | 0.645700 / 1 / 3 / 0.908269 | 0.457627 / 8 / 8 / 0.883721 |
| test_6_hard_PXL_20261113_154422245_hard | 0.5/48/3 | 0.965951 | 0.521784 / 4 / 5 / 0.651047 | 0.686812 / 1 / 4 / 0.666999 | 0.548811 / 14 / 7 / 0.645065 |
| Mean | — | — | 0.688112 / 2.000000 / 3.666667 / 0.835819 | 0.769781 / 0.666667 / 3.000000 / 0.843290 | 0.556015 / 9.333333 / 6.666667 / 0.818798 |

## All-video grid and flatness

Best config: **0.5/48/6**, mean IDF1 **0.854629**, total IDSW 4. Is the selected best the final config? **no**.

Final mean IDF1: **0.769781**; rank with all tie-breaks: **28/96**; IDF1-only competition rank: **28/96**.

Top-10 mean IDF1 range: **0.817895–0.854629** (spread **0.036733**).

| Rank | Knobs | Mean IDF1 | Total IDSW |
|---:|---|---:|---:|
| 1 | 0.5/48/6 | 0.854629 | 4 |
| 2 | 0.4/48/6 | 0.854138 | 4 |
| 3 | 0.6/48/6 | 0.853773 | 6 |
| 4 | 0.3/48/6 | 0.851065 | 6 |
| 5 | 0.7/48/6 | 0.850676 | 16 |
| 6 | 1/48/6 | 0.850571 | 14 |
| 7 | 0.3/24/6 | 0.839180 | 4 |
| 8 | 0.5/48/3 | 0.817895 | 4 |
| 9 | 0.5/48/1.5 | 0.817895 | 4 |
| 10 | 0.5/48/0.9 | 0.817895 | 4 |

## Single-knob ablations

Reset one knob to its untuned value, with the other two at final. Cells are IDF1 / IDSW / predIDs; mean counts are arithmetic means, not totals.

| Variant | Knobs | final_test_sample_2_PXL_20261113_155046638_easy | final_test_sample_PXL_20261113_155046638_medium | test_6_hard_PXL_20261113_154422245_hard | Mean |
|---|---|---|---|---|---|
| Final | 0.5/24/3 | 0.976832 / 0 / 2 | 0.645700 / 1 / 3 | 0.686812 / 1 / 4 | 0.769781 / 0.666667 / 3.000000 |
| Untuned | 1/6/0.9 | 0.661607 / 6 / 5 | 0.457627 / 8 / 8 | 0.548811 / 14 / 7 | 0.556015 / 9.333333 / 6.666667 |
| Reset detection_iou_gate | 1/24/3 | 0.976832 / 0 / 2 | 0.563182 / 3 / 4 | 0.546875 / 8 / 5 | 0.695629 / 3.666667 / 3.666667 |
| Reset process_noise_boxes_s | 0.5/6/3 | 0.661607 / 6 / 5 | 0.457926 / 7 / 6 | 0.499358 / 5 / 5 | 0.539630 / 6.000000 / 5.333333 |
| Reset lost_growth_boxes_s | 0.5/24/0.9 | 0.976832 / 0 / 2 | 0.645700 / 1 / 4 | 0.546479 / 2 / 4 | 0.723003 / 1.000000 / 3.333333 |

## Interpretation limits

Only three practice videos are available. The final config and grid were already informed by these videos; LOO refits grid selection but cannot undo that prior exposure. Closeness-to-final tie-breaking also encodes this prior. This is a sensitivity/overfitting check, not independent validation. Untuned resets only the three knobs on the current tracker, not an older implementation. Single-knob effects can interact.


Full report and default configuration: `.agent/loo_results.md`. Reproduce with `python3 scripts/loo_idlayer.py --cache-dir <practice-cache> --videos <practice-root> --out .agent/loo_results.md`.

## ID-recovery layer: post-review final (2026-11-21)

Mac arm64 CPU (Darwin 25.6.0), Python 3.13.15, cached YOLOv8s detections (imgsz 832, conf 0.05) and cached camera transforms, default `TrackerConfig` (0.5 / 24 / 3), scorer IoU 0.5. Cross-model review (agy on Codex's files, Codex on agy's files) gave 8 confirmed bugs, fixed in one round: association-aware box dedup (two overlapping drones that two existing tracks explain are no longer merged), 1e-9 s tolerance on time gates, similarity-scale sky sizes under roll, speed bound on active-miss prediction, birth measurement counted once, masked phase-correlation fallback, per-second blind decay with fps threaded through, and the cache writer now rejects gapped or mixed-size image sequences.

| Video | Baseline BoT-SORT IDF1 / IDSW / IDs | Pre-review IDF1 / MOTA / IDSW / IDs | Post-review IDF1 / MOTA / IDSW / IDs |
|---|---|---|---|
| Easy | — | 0.977 / 0.955 / 0 / 2 | 0.977 / 0.955 / 0 / 2 |
| Medium | — | 0.646 / 0.908 / 1 / 3 | 0.962 / 0.924 / 0 / 3 |
| Hard | — | 0.687 / 0.667 / 1 / 4 | 0.520 / 0.656 / 4 / 4 |
| Pooled | 0.487 / 36 / 63 | 0.743 / 0.784 / 2 / 9 | 0.721 / 0.781 / 4 / 9 |

Both large per-video changes are single re-entry decisions at the reuse threshold (birth_cost 3.0 − reuse_margin 0.4 = 2.6). Medium: GT1 exits the right edge at f389 and comes back at the same edge at f402, heading the other way. The lost prediction had carried on ~620 sky-px past the edge, the pre-review re-entry cost was 2.88, and a new ID 3 covered f406–710. That re-entry is now accepted. Hard: at f559 the re-entry of GT2 costs 2.613, misses by 0.013 and gets new ID 4. Lost ID 2 then absorbs GT1 at f782 (cost 1.53 after a 3.8 s gap), giving a chain of switches. Neither pooled number is robust to ±0.02 in cost.

Leave-one-video-out on the post-review code (96 configs × 3 videos): mean held-out IDF1 **0.819** vs shared final **0.820** vs untuned 0.577. Pre-review it was 0.688 vs 0.770. Post-review, `lost_growth_boxes_s` has no measurable effect (ablation identical), dedup gate reset costs 0.004 mean IDF1 and +2 IDSW/video, process-noise reset costs 0.209. The best all-video config is 0.3/24/3 (0.897 mean). It was not adopted, to avoid tuning further on the same 3 videos. Full tables: `.agent/loo_results_fix1.md`.

Extra no-GT videos (4): predicted IDs 3/1/1/3 (8 total, pre-review 8; untuned 15), re-entries 12, frames with output 6,412. Tracker-only latency 0.156 / 0.229 ms/frame mean/p95 on practice; cached stabilizer 2.07 / 3.34 ms. End-to-end FPS, mAP@50 and Pi numbers not measured here. `python3 -m pytest -q`: **142 passed**.

Limits: three practice videos, all previously seen; cached T matrices come from the pre-fix stabilizer (F6/F7 checked by unit tests only, caches not regenerated); no appearance cue, so long-gap re-entry with two lost IDs can pick the wrong one; a perfect-overlap "bounce" of two identical boxes is ambiguous by motion alone.

- 2026-11-21 DFC 3.34 execution: dedicated Colab x86_64 CPU (2 cores, 12.67 GB RAM), isolated Python 3.10.22. Compiler installed/imported; custom 576×1024 ONNX translation 8.09 s, parsed HAR 44,974,080 bytes. Prepared 500 train JPEGs as 884,736,000-byte RGB uint8 array; CPU optimization level 0 consumes 64 calibration entries. SDK logs confirm default YOLOv8 NMS runs on CPU. Quantization running; HEF and Pi custom-model performance not measured yet. Separate CNN GPU runtime preserved.

## Custom detector HEF compiled and benchmarked — 2026-11-21

- Compile host: dedicated x86_64 Colab CPU (2 cores, 12.67 GB RAM), Python 3.10.22, DFC 3.34. ONNX translation 8.09 s; quantization 218.11 s. Compile-only retry reused quantized HAR: mapping 2m33s, kernel compile 54s, total retry wall time 264.19 s. Prepared 500 train images; optimization level 0 consumed 64; no detector retraining.
- Artifact: yolov8s_drone_576x1024.hef, 9,768,821 bytes; SHA256 916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f. Header version 2; single HAILO8 context; UINT8 NHWC 576×1024×3 input, FLOAT32 by-class NMS output, one class/max 50. Default YOLOv8 NMS runs on CPU. Existing Pi HailoRT/firmware 4.23 parsed and executed it; no upgrade.
- Raspberry Pi 5 + Hailo-8, Python 3.13.5, 1080p practice medium clip, ffmpeg decode-scale, custom model score 0.05, placeholder SimpleTracker, no draw: inflight 2 full **85.96 FPS**, p50/p95/max **33.02/37.38/56.22 ms**; inflight 4 full **115.76 FPS**, **36.68/45.17/52.25 ms**. Each run: 683 measured frames after 30 warmup, 1,152 valid six-column MOT rows; no JSON errors. Full FPS includes decode, inference, CPU NMS conversion, placeholder tracking and MOT write.
- Same Pi, infer-only inflight 4: 1,000 measured frames after 30 warmup, **128.95 FPS**, p50/p95/max **30.92/30.94/31.00 ms**; generated input to ordered completion, excludes NMS conversion/tracking.
- Raw JSON/MOT/parse/compile log evidence retained in ignored runs/pi-custom334/. Quantized accuracy (mAP@50, IDF1, MOTA, ID switches) and full CNN/SkyTracker/cloud throughput are **not measured** by these runs. Host checks: 203 passed, 6 skipped; two focused persistence checks passed.

## 2026-11-21 — One-command pipeline and baseline radar backup

Hardware: Darwin arm64 CPU, Python 3.13.15. Existing detector inference only; no training. Complete cached practice replay through `scripts/run_pipeline.py`, then `scripts/baseline_eval.py --score-dir`: pooled IDF1 **0.720636**, MOTA **0.781085**, **4 ID switches**, **9 predicted IDs**. Hard sequence: IDF1 **0.520133**, MOTA **0.655533**, **4 switches**. Defaults match the existing no-cloud ID layer; CNN/cloud disabled. mAP@50 and Pi performance not measured.

The baseline hard radar MP4 contains all **1,375 decoded frames** at 1920×1080, 30 FPS; **1,893 MOT rows**, 4 predicted IDs. Visual sample inspected. Encoding plus decoding/cached tracking/writing took 10.101 s (**136.119 cached-replay FPS**); this excludes detector and stabilization computation and is not inference throughput. No audio is copied. The known protected SkyTracker NumPy determinant warning recurred during replay; source unchanged and scores match baseline.

Real YOLO CPU inference smoke on the first **150 easy-video frames** with the existing checkpoint: **194 rows**, 2 observed IDs, **10.041 s / 14.938 FPS**, including decode, inference, stabilization, tracking and MOT writing. This is a short smoke with startup included, not a warmed benchmark or full-clip score. Full suite: **241 passed, 2 skipped**, one existing pandas warning. Artifacts were kept outside git under the external pipeline output directory; no videos, weights or data committed.

After reconciling the cloud evaluation branch with the pipeline branch: **249 passed, 2 skipped** on the same Darwin arm64 CPU environment. Cloud source, adapter and aligned PD utility exactly match the reviewed cloud branch.

## 2026-11-21 — custom Hailo detector in the complete sky-tracking command

Hardware: actual Raspberry Pi 5 + Hailo-8, installed HailoRT 4.23, Python 3.13.5, NumPy 2.2.4, OpenCV 4.10.0, SciPy 1.18.1; OpenCV four threads, OpenBLAS one. User-approved DFC 3.34 custom HEF SHA256 `916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f`, input 576×1024 RGB, one class, by-class NMS, score 0.05. No training, new model download or runtime upgrade. Measured serially under the shared Pi benchmark lock after compiler-owner clearance.

Actual `run_pipeline.py --hef`, no cached detections: full medium clip **713 frames**, **765 six-column rows**, **5 predicted IDs**, **40.110 s / 17.776 FPS**. Frame latency mean/p50/p95/max **56.25/55.55/71.74/87.78 ms** includes decode, resize/color conversion, Hailo inference/NMS, fresh CameraMotion, current SkyTracker and MOT writing; no warmup excluded. HEF setup/video-open/model-load are outside the pipeline timer. CNN/cloud/rendering off. GT used only for scoring: **IDF1 0.830409**, **MOTA 0.903101**, **6 switches**. This is actual custom-HEF output; prior cached scores are not transferred. mAP@50 unmeasured; this single practice clip is not independent generalization evidence.

Same medium first150: 17.522 FPS, p50/p95 56.80/69.12 ms, 145 rows. With full-HD radar MP4 encoding: **12.150 FPS**, p50/p95 **80.53/108.99 ms**; recording decoded all150 frames, six-column rows validated and sample frame visually inspected. Three-run temperatures 65.3→79.6°C; sampled throttled flags `0xe0000` show historical flags and no current low-bit flags at those sample points. This is not continuous thermal monitoring or a sustained cooled-board guarantee.

Stage-instrumented same150-frame synchronous replay: **17.042 FPS**; mean/p95 decode **10.34/14.62 ms**, detector **28.50/33.76**, stabilization **18.29/29.42**, tracker **1.47/3.01**, writing **0.034/0.068**. Capture/header timings are advisory; later optimization must preserve frame order and source coordinates. The synchronous path is below30 FPS; async/decode overlap is next, not claimed complete.

Mac Darwin arm64 CPU full suite **266 passed, 2 skipped**, one existing pandas warning. Fake-backend tests cover RGB/rounded letterboxing, inverse box projection, scores/classes, native NMS validation and resource cleanup; pipeline tests cover inference failure preserving prior output and substantial early-decode truncation. A reproduced prior bug silently replaced output after premature EOF; the new guard tolerates max(2frames,1%) header-count drift. Hard cached1375-frame output stays byte-identical to the earlier no-cloud baseline. Hardware artifacts and source hashes remain outside git in the external Pi-pipeline output directory.
## Controlled float ONNX vs 64-entry HEF accuracy — 2026-11-21

Existing static single-class 576×1024 ONNX, Mac arm64 CPU, Python 3.14.6,
Ultralytics 8.3.253, ONNX Runtime 1.32.0 CPUExecutionProvider, OpenCV 5.1.0.
Unchanged SkyTracker/stabilizer source matches the Pi branch. The complete medium
video decoded 713 frames. Detector controls fixed to confidence 0.05, NMS IoU
0.6, max_det 50, class 0, rect false, exact 576×1024 input; CNN/cloud off.
No training, parameter fitting or new models. All predictions rescored with
baseline_eval.py against the same GT at IoU 0.5 (GT spans 710 frames):

- Float ONNX: **IDF1 0.818478, MOTA 0.909561, 5 ID switches, 5 IDs**, detection F1 0.957710, precision 0.964613, recall 0.950904; 27 false positives, 38 misses, 763 output rows.
- Actual Pi 64-entry HEF + SkyTracker: **IDF1 0.830409, MOTA 0.903101, 6 switches, 5 IDs**, detection F1 0.955166, precision 0.960784, recall 0.949612; 30 false positives, 39 misses, 765 output rows.
- Earlier 832 cached baseline: **IDF1 0.961812, MOTA 0.923773, 0 switches, 3 IDs**, detection F1 0.961812. This differs input geometry, original NMS defaults (IoU 0.7/max_det 300), and cached camera transforms; its NPZ has no checkpoint hash.

Lineage: local detector best.pt matches the known Drive checkpoint exactly
(22,526,570 bytes, MD5 d5161993ce3349913d2bbc865f2f2bf9; SHA256
7debfded389738715dabaa44f70172808c1088b3c70e8dcd5dd1923ded64a8ae).
Loading/fusing that checkpoint in memory yields **127 named parameter tensors
bit-exact** to the ONNX initializers (max difference 0; remaining 13 initializers
are exported graph constants). No model was trained or exported by this check.

Interpretation: the larger change from the old 832 cache also appears in the
float ONNX run; these results **do not establish quantization as its cause**.
The float/HEF comparison still combines quantization, runtime/postprocessing and
platform/preprocessing/stabilization numerics. One previously used practice video
cannot establish generalization; mAP remains unmeasured. Raw predictions, actual
controls, lineage checks and three independent score reports are external under
`_hailo_out/accuracy/` (comparison.json). Score-only report CLI defaults are not
inference settings; use the accompanying controlled.json for actual controls.

Calibration flag correction: earlier --calib-size 500 prepared 500 images but
DFC used its default 64. The compiler now explicitly configures the actual
loaded count. Two boundary regression checks failed before the fix and pass
after it. A separate train-only cal500 run is prepared, retaining the validated
64-entry artifact. Full host suite **205 passed, 6 skipped**; no 500-entry result
is claimed until SDK execution confirms it.

## ID-recovery layer on the Pi, ground-truth boxes: camera correction on vs off (2026-11-21, Almoez)

Raspberry Pi 5 Model B Rev 1.1, CPU only (Hailo not used), Debian 13, Python 3.13.5, OpenCV 4.10.0, NumPy 2.2.4, SciPy 1.18.1. Every `gt.txt` box is fed to `SkyTracker` as a detection with score 0.9, so detector misses and false alarms are excluded; any ID error comes from the stabiliser or the tracker. Default `TrackerConfig` (0.5 / 24 / 3), `backfill=True`. Run with `scripts/bench_idlayer_gt.py`, scored with `scripts/baseline_eval.py --score-dir` (IoU 0.5).

| Video | Camera correction on: IDF1 / MOTA / IDSW / IDs | Camera correction off: IDF1 / MOTA / IDSW / IDs |
|---|---|---|
| Easy | 0.915 / 0.993 / 3 / 3 | 0.915 / 0.993 / 3 / 3 |
| Medium | 0.725 / 0.983 / 5 / 3 | **0.999 / 0.999 / 0 / 2** |
| Hard | 0.726 / 0.995 / 4 / 4 | 0.806 / 0.996 / 4 / 5 |
| Pooled | 0.768 / 0.992 / 12 / 10 | **0.872 / 0.996 / 7 / 10** |

Per-frame cost on the Pi CPU (mean, p95 in brackets):

| Stage | Easy | Medium | Hard |
|---|---|---|---|
| Decode 1080p (OpenCV) | 6.6 ms | 6.3 ms | 6.8 ms |
| CameraMotion | 9.1 ms (16.5) | 9.2 ms (16.4) | 8.0 ms (14.5) |
| SkyTracker | 0.79 ms | 0.70 ms | 0.78 ms |

- Camera correction is about 5× slower on the Pi than on the Mac (Mac arm64 CPU, same script: 1.7–1.9 ms) and caps the ID layer at about 100–113 fps on one core.
- `backfill=True` vs `False` (same Pi runs): missed boxes drop from 18 / 30 / 46 to 3 / 8 / 7 (easy / medium / hard) with camera correction on, and from 18 / 13 / 44 to 3 / 1 / 5 with it off; ID switches are unchanged.
- Cross-check on the Mac (OpenCV 5.1.0, camera correction on, no backfill): medium IDF1 0.576 / 3 IDSW / 4 IDs vs 0.718 / 5 / 3 on the Pi. The same code gives different ID decisions on the two machines.
- Limits: perfect boxes only; real detections may change the picture, so camera correction should be re-checked on cached real detections before changing the default. Even with correction off, easy gets 3 IDs for 2 drones and hard 5 for 2: the remaining errors are re-entry decisions. During these runs the Pi reached 77.9 °C and reported `throttled=0xe0000` (soft temperature limit and throttling occurred); timings were stable across repeated runs.

## Camera correction on vs off with simulated detector errors (2026-11-21, Almoez)

Same script with `--noise-seed N`: each gt box is jittered (5 % of box size), missed with probability 0.15 per frame, dropped for 5–20 frames with probability 0.01 per frame (miss bursts), and about 0.1 false alarms per frame are added (scores 0.3–0.95 for drones, 0.3–0.75 for false alarms). This gives detection F1 0.83–0.87, close to the Mac baseline detector (P 0.88–0.91, R 0.75–0.85). For each seed, on and off see identical detections. `backfill=True`, default `TrackerConfig`, scored with `primesol.evaluation` (IoU 0.5).

| Seed | Pi 5 CPU: pooled IDF1 on → off | Pi IDSW on → off | Mac arm64: pooled IDF1 on → off |
|---|---|---|---|
| 0 | 0.558 → **0.737** | 12 → 8 | 0.575 → **0.737** |
| 1 | 0.637 → **0.696** | 12 → 21 | 0.591 → **0.696** |
| 2 | 0.598 → **0.734** | 19 → 14 | 0.620 → **0.734** |
| 3 | 0.529 → **0.599** | 14 → 15 | 0.529 → **0.599** |
| 4–7 | not run on the Pi | | off better in 2 of 4 (0.549 → 0.626, 0.618 → 0.544, 0.570 → 0.554, 0.469 → 0.482) |

- Pi: off is better in 4 of 4 seeds, mean +0.111 IDF1 (min +0.059). Mac: off better in 6 of 8, mean +0.056 (min −0.073).
- Camera correction off gives identical results on the Mac and the Pi; on, the two machines disagree.
- ID switches do not drop consistently (seed 1: 12 → 21), so remaining errors are re-entry decisions, not camera motion.
- Decision recorded in docs/DECISIONS.md: camera correction off by default (`--camera-correction on` re-enables it). Re-check with cached real detections when the trained detector exists.
- The Pi reached 82.9 °C during these runs and reported `throttled=0xe0008` (soft temperature limit active).

## 2026-11-21 — ordered async pipeline, camera-mode validation and 720p backup

Hardware/input: actual Pi 5 + Hailo-8, existing HailoRT4.23, Python3.13.5, OpenCV4.10.0/SciPy1.18.1/NumPy2.2.4; OpenCV4 threads/OpenBLAS1, no OS/runtime changes. All runs use the **original64-entry-calibration HEF** SHA256 `916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f`, 576×1024 RGB, NMS score0.05. The later actual500-entry HEF is a separate artifact and is not used for these numbers. Source/video/HEF hashes recorded; Pi practice video bytes/SHA256 match local originals. Serialized benchmark lock held; no competing benchmark or training. Thresholds, model and tracker parameters frozen across all practice clips; GT only scored predictions.

**Controlled medium713-frame camera A/B, actual async4+OpenCV inference:** camera **off** gives83.262 FPS, IDF1 **0.956802**, MOTA **0.921189**, **2 switches**; camera **on** gives48.207 FPS, IDF1 **0.830409**, MOTA **0.903101**, **6 switches**. Off frame-read→ordered-write latency p50/p9547.79/49.33ms; on76.73/106.48ms. Off follows the already-decided shared default, now verified with actual detector outputs. No per-video settings selected. CameraMotion and SkyTracker implementations remain unchanged. Both modes are explicit in CLI and JSON. With correction on, async output is byte-identical to the original synchronous medium result (17.776 FPS), separating the scheduling change from the camera-mode change.

**Full actual default-off three-video evaluation, no caches/CNN/cloud/rendering:** easy511decoded frames83.603 FPS, IDF1 **0.903990**, MOTA0.957055,3 switches; medium713 frames83.262 FPS, IDF1 **0.956802**, MOTA0.921189,2 switches; hard1375 frames73.858 FPS, IDF1 **0.590397**, MOTA0.606181,4 switches. `baseline_eval.py --score-dir` over these exact Pi predictions gives pooled **IDF1 0.738428**, **MOTA 0.753547**, **9 switches**, **12 predicted IDs**,3642 six-column rows.2599 frames were decoded; the scorer's2595-frame count reflects GT/prediction extent, not skipped decoding. mAP@50 not measured. The earlier832px cache baseline0.720636/hard0.520133 uses different detections; this comparison does not isolate a model, quantization or tracker improvement. Three already-used practice clips are not independent generalization evidence.

**Actual720p radar recording:** medium camera-off40.370 FPS, queued latency p50/p9598.77/103.67ms; camera-on29.748 FPS,128.07/159.98ms. Each720p MP4 decoded all713 frames at1280×720/30 FPS; corresponding MOT files are byte-identical to their headless-mode predictions. Hard default-off recording processes all1375 frames at **34.020 FPS** (p50/p95108.92/157.42ms); all frames decoded and source-coordinate MOT is byte-identical to the hard headless result. Representative medium/hard frames visually inspected. The radar says IMAGE with correction off, SKY with it on. No GUI window opens and audio is not copied.

**Sustained checks:** correction-on headless ran eight complete medium iterations,5704 frames over120.489 wall-seconds, **47.340 aggregate FPS**, per-run47.934→46.352 FPS; all eight MOT outputs byte-identical to synchronous-on baseline. Default-off720p recording ran seven complete iterations,4991 frames over126.409 wall-seconds, **39.483 aggregate FPS**, per-run40.162→38.518 FPS; all MOT outputs byte-identical to the fixed off reference and final MP4 decoded713 frames. Each iteration resets tracker/HEF; wall aggregates include those resets. This is sustained repeated-clip processing, not a continuous multi-minute identity sequence. On headless temperature63.1→84.0°C; off recording 55.4°C→82.3°C. Flags changed from0xe0000 to0xe0008: current soft-temperature-limit bit became active; no overclock/cooling/OS adjustments. Flags sampled at iteration boundaries, not continuously. [Official flag definitions](https://www.raspberrypi.com/documentation/computers/os.html#vcgencmd). Do not claim a cooled or indefinite-duration guarantee.

**Decoder ablation:** async4+FFmpeg full-resolution BGR medium45.165 FPS but IDF1 **0.649384**, MOTA0.910853,4 switches; it changes downstream identities, so original OpenCV remains default. FFmpeg is explicit opt-in only. This observation does not by itself isolate pixel conversion, motion estimation or numerical ordering as the cause. Its short-preview teardown initially waited for a blocked flush; the owned read pipe now closes before waiting. Partial frames/errors are rejected and owned processes/jobs are cleaned up.

**Verification:** full current-main suite on Darwin arm64 CPU: **295 passed,7 skipped**, one existing pandas warning. Includes out-of-order callback/frame-score identity, pending-job fences on early consumer exit/errors, malformed/partial decoder cleanup, both camera modes against the evaluator, camera-off stabilizer bypass and resized-recording/MOT equivalence. Real HailoRT callback keyword completion_info was reproduced and corrected; fake backend now exercises that keyword. Mac FFmpeg test is skipped because ffmpeg is not installed there; actual Pi FFmpeg ablation ran separately. No Mac training or new model download. Artifacts remain outside git under the external Pi-pipeline output folder: camera_results, additional_results, practice_off/scored, opencv_sustained_results and recording_sustained_results, each with source/input hashes and thermal records.

- Calibration follow-up execution verified on the same dedicated Colab CPU: the SDK accepts explicit batch_size=1/calibset_size=500 and reports **Using dataset with 500 entries for calibration**. This confirms the flag-semantics fix, not completion or improved accuracy. New cal500 run remains in progress; the validated 64-entry artifact is retained. After rebasing the fix onto current main (including Pi pipeline and camera-correction work), the combined suite passes **289 tests, 6 skipped**.

After integrating main5b23a4c calibration-count fixes into the async pipeline follow-up: **297 passed,7 skipped** on Darwin arm64 CPU, one existing pandas warning. Compiler source/tests retained exactly from main; runtime pipeline measurements remain the labeled original64-entry HEF runs.

## 2026-11-21 — native-size720p HUD readability

The radar was drawn at300×210px on the1080p source and then shrunk to200×140px by720p encoding, making its legend hard to read. The rendering copy now resizes first; observed boxes use an explicit pixel scale while radar view corners and tracker states retain original source coordinates. The resulting720p HUD is300×210px, legend font0.42 and IDs0.4. Original CNN inputs, detections, tracking transforms and six-column output are retained.

Actual Pi5/Hailo8 with retained64-entry HEF, same camera-off/OpenCV/async4 settings: a150-frame hard-video720p recording decoded all150frames at1280×720. Its MOT is byte-identical to the first150-frame prefix of the pre-change full hard reference (SHA256 `c3a10dd2ba21c49b695a5580463ecb52e7d23d0e258a4eb50b12662f1b833f04`). Native-size frame80 visually inspected: legend and IDs readable. Existing pipeline regressions15passed; full Darwin arm64 suite297passed7skipped, one existing pandas warning. Short rendering QA only; no sustained throughput rerun. External evidence: hud_results/validation.json, hard150.mp4 and frame80.png in the Pi-pipeline output directory. Pi lock released afterwards.

## Camera-mode parity on saved practice detections

2026-11-21, Mac arm64 CPU, three existing 832px detection caches, 2,599 frames. The one-command pipeline in the Pi pipeline worktree and the ID evaluator wrote byte-identical MOT outputs on each clip with default correction off and explicit correction on. CNN and possibility cloud were off in every run. Pooled off/on IDF1 was 0.780364/0.720636, MOTA 0.772462/0.781085 and ID switches 7/4. These are cached replay results.

## 2026-11-21 Kalman and assignment audit

Hardware: AMD EPYC 9V74 80-Core Processor, Linux x86_64 CPU, Python 3.12.14; NumPy 2.5.5, SciPy 1.18.1. Synthetic, default-config tracker; no detector.
64 new mathematical/assignment tests and 102 existing tracker/stabilizer tests passed; 100 exhaustive assignment comparisons matched.
270 sequences / 31,230 frames: clean mean IDF1 0.991 (0 switches), noisy crossing 0.757 (16 switches across 30 runs), dense crossing 0.326 (612 across 30).
Constant-velocity raw / predicted / filtered position RMSE: 4.158 / 7.190 / 3.703 px, with known associations.
Full suite on main 5b23a4c plus audit: 353 passed, 3 failed (two absent-Ultralytics checks, one 4.050 ms CPU cloud timing against 2 ms), 3 skipped.
End-to-end FPS and mAP@50: not measured. No real-video, Pi, or Hailo claim.
Protocol, MOTA, all seeds and sensitivity: [audit](KALMAN_HUNGARIAN_AUDIT.md), [JSON](kalman_hungarian_results.json).

## Completed all-500 calibration and matched Pi evaluation — 2026-11-21

Dedicated x86 Colab CPU, DFC 3.34, Python 3.10.22, optimization level 0:
Statistics Collector actually consumed **500/500 train images**, finishing in
15m30.47s; optimization 1000.38s, mapping 2m26s, kernel compile 55s, timed compile/output stage
273.78s. New HEF is 9,766,143 bytes, header 2, SHA256
91c091216b53c1a2ec0e67002b5db37e4f8e9ffc7039513c1decc70b192d426c.
It parses and executes on existing Pi HailoRT/firmware 4.23. The known 64-entry
HEF SHA256 916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f
was checked unchanged before/after; models and original outputs are retained.

Pi 5 + Hailo-8, Python 3.13.5, identical frozen staged async pipeline/source/video
checksums, OpenCV decoder, inflight 4, cv2 threads 4, OPENBLAS_NUM_THREADS=1,
OMP_NUM_THREADS=4, camera correction OFF, CNN/cloud OFF, detector 576×1024,
confidence 0.05/NMS IoU 0.6/max_det 50, unchanged SkyTracker defaults. Three
complete videos: **2,599 decoded frames**. baseline_eval.py independently scores
both variants against identical GT at IoU 0.5 (GT spans total 2,595 frames):

- 64 entries: pooled **IDF1 0.738428, MOTA 0.753547, 9 switches, 12 IDs**, detection F1 0.878817; 462 false positives, 415 misses.
- 500 entries: pooled **IDF1 0.800330, MOTA 0.749374, 9 switches, 12 IDs**, detection F1 0.877338; 487 false positives, 405 misses.
- Easy (64→500): IDF1 **0.903990→0.903306**, MOTA **0.957055→0.955828**, switches 3→3.
- Medium: IDF1 **0.956802→0.797732**, MOTA **0.921189→0.886305**, switches 2→1.
- Hard: IDF1 **0.590397→0.760902**, MOTA **0.606181→0.612662**, switches 4→5.

New-500 throughput: medium complete 713-frame run including 1280×720 radar encode
**39.84 FPS**, queue-inclusive latency p50/p95 **100.33/105.16 ms**; easy 511-frame
headless **83.28 FPS**, hard 1,375-frame headless **73.99 FPS**. Do not pool speeds
across render modes. All 3,677 new MOT rows have exactly six columns; all 713
medium MP4 frames decoded. The retained 64-entry medium headless and 720p MOTs
are byte-identical. New-run current thermal-limit bits stayed clear: medium
50.5→66.4°C, easy 51.6→60.9°C, hard 62.0→71.9°C; flags 0xe0000 are historical.

Interpretation: 500 entries improve hard/pooled identity on these practice clips
but worsen medium and pooled MOTA, adding 25 false positives while removing 10
misses. This is not a uniform accuracy improvement. The 500 count corrects the
pre-existing requested calibration size; no thresholds, camera modes or tracker
knobs were fitted using this comparison. mAP and independent generalization are
not measured. Renderer-only HUD changes made afterward preserve MOT behavior;
these timings refer to frozen source SHA256
f1d6b8bed15e166d2c5d570d0e2ce2060bd46a304d6a2904390ef67556a4d9ec.

External evidence: _hailo_out/cal500_validation/{comparison.json,scored64/,
scored500/,pred64/,pred500/,hardware_validation.json,
additional_hardware_validation.json,cal500.log,medium_cal500.mp4}. Model and raw
outputs remain outside git. Host checks on current main: **353 passed, 6 skipped**.

- Final cal500 evidence reconciliation with current tracking-default/cloud-map review: combined host suite **360 passed, 6 skipped**. Both sides of shared records retained; no new device measurements or source behavior changes in this documentation follow-up.

## 2026-11-21 — Run-1 detector on Pi + Hailo, frozen deployed SkyTracker

Hardware: Raspberry Pi 5 + Hailo-8, HailoRT/firmware 4.23; Python 3.13.5, OpenCV 4.10.0, NumPy 2.2.4, SciPy 1.18.1. Actual run-1 source is pinned to `3aa4d05`; current main's subsequent tracker changes are not part of these measurements. OpenCV four threads, OPENBLAS/OMP one thread; no system setting changes. No tracker overrides: camera correction off, CNN/cloud off, motion weight default zero, ordered async four slots, complete clips, no rendering. HEF `drone_run1_576x1024.hef`, SHA256 `eb779871650d6dd7a5918d4397057c604c9ff9ab61d9db64ff04c6315ac555c5`. Supplied notebook already asserted 500 calibration entries; compilation was not repeated here. Installed Ultralytics LICENSE was read: AGPL-3.0. No model, cache, video or new dependency is committed.

| HEF | Clip | E2E FPS | IDF1 | MOTA | IDsw | #IDs | Det F1 | Returns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cal500 | easy | 82.299 | 0.903306 | 0.955828 | 3 | 3 | 0.979414 | 0/1 |
| cal500 | medium | 83.275 | 0.797732 | 0.886305 | 1 | 4 | 0.945180 | 1/1 |
| cal500 | hard | 75.601 | 0.760902 | 0.612662 | 5 | 5 | 0.810877 | 3/9 |
| cal500 | pooled | 78.856 | 0.800330 | 0.749374 | 9 | 12 | 0.877338 | 4/11 |
| run1 | easy | 84.336 | 0.718431 | 0.559509 | 0 | 2 | 0.718431 | 0/1 |
| run1 | medium | 85.518 | 0.399173 | 0.249354 | 0 | 1 | 0.399173 | 0/1 |
| run1 | hard | 70.272 | 0.251309 | 0.235793 | 2 | 2 | 0.383407 | 0/9 |
| run1 | pooled | 76.524 | 0.407619 | 0.312100 | 2 | 5 | 0.477037 | 0/11 |

Run-1 FPS is measured in separate live pipeline runs without detection logging; each is byte-identical to its capture run. Cal500 speeds come from the existing integrated-main `9ea743d` headless runs (82.299/83.275/75.601), not the older 64-entry model's 73.9–83.6 range. Pooled FPS is total decoded frames / summed processing seconds across independent complete clips; #IDs sums separate clip ID spaces. Both sets decode 2,599 frames; scorer extent is 2,595. Detection F1 measures emitted track boxes, not raw detector mAP. Practice clips were tuned on, so scores are not blind. No mAP@50 or independent generalization measured.

Separate `scripts/pi/bench_pi.py --mode full` throughput: easy 119.215 FPS (481 measured frames), medium 118.733 FPS (683 measured frames), hard 84.711 FPS (1345 measured frames). This is the placeholder SimpleTracker with automatic FFmpeg scaled RGB decoding, score .25 and 30 warmup frames excluded, not the deployed SkyTracker pipeline above. Its FPS is not used for the paired tracking comparison.

Run-1 has 2,468 misses / three false positives, versus cal500's 405 / 487. Its lower switch count does not offset the missing observations. Keep cal500 as the demonstrated detector; this result does not isolate the reason for run-1's poor scores or establish that compilation caused it. The supplied x86 case2 run is a different detector/runtime/score setup (confidence .10 versus deployed .05, 1024 square versus HEF 576×1024): its 5/11 camera-off returns are context, not a paired quantization comparison.

Each failed return below was classified from the unmodified PR36 explainer and byte-identical instrumented replay. Support is at IoU ≥0.5 in the scorer's decisive pre-exit or return window. Three detector misses; eight insufficient-score confirmation failures; zero wrong-ID assignment failures. Hard824→849 has one high-score seed but only weak follow-up observations, so it never confirms before exit; this is insufficient sustained score evidence, not a joint-assignment rejection.

| Clip | Exit→return frame | Cause | Decisive-window evidence |
|---|---|---|---|
| easy | 372→434 | low score | 30 supporting frames; 0 at score ≥0.5 |
| medium | 219→352 | low score | 10 supporting frames; 0 at score ≥0.5 |
| hard | 25→75 | low score | 14 supporting frames; 0 at score ≥0.5 |
| hard | 303→555 | low score | 24 supporting frames; 0 at score ≥0.5 |
| hard | 649→678 | detector miss | 0 supporting frames; 0 at score ≥0.5 |
| hard | 824→849 | low score | 16 supporting frames; 1 at score ≥0.5 |
| hard | 848→928 | low score | 2 supporting frames; 0 at score ≥0.5 |
| hard | 988→1015 | detector miss | 0 supporting frames; 0 at score ≥0.5 |
| hard | 1031→1087 | low score | 42 supporting frames; 0 at score ≥0.5 |
| hard | 1130→1148 | low score | 28 supporting frames; 0 at score ≥0.5 |
| hard | 1314→1341 | detector miss | 0 supporting frames; 0 at score ≥0.5 |

Thermal scope: batch easy59.3→72.5°C, medium73.0→79.6°C, hard79.6→83.4°C; hard finishes with active soft limit `0xe0008`. An intermediate sample reached84.0°C; final independent idle check59.8°C/`0xe0000` (historical bits only). Hard speed therefore includes a warm-device/soft-limit condition. No reboot, power-cycle, settings change or shutdown. Shared benchmark lock released and no benchmark processes remain.

External evidence: `_run1/pi/{hardware_validation.json,capture/,throughput/,bench_pi/,scored_run1/,scored_cal500/,case2/,diagnosis.csv,diagnosis_classified.csv,diagnosis_evidence.json}`; lossless caches `_run1/pi/cache_run1/` with manifest and READY. All three captures, throughput MOTs and Darwin arm64 host cache replays are byte-identical; source/video/GT/HEF/cache/MOT hashes recorded. Source hashes match the requested checkout (Apple archive sidecars excluded from source verification). Reproduce capture: `python scripts/run_pipeline.py --source <clip>/video.mp4 --hef drone_run1_576x1024.hef --out <pred>/<clip>.txt --dump-detections <cache>/<clip>.npz`; omit dump for FPS. Score with `baseline_eval.py --score-dir`, Case2 score-only defaults gap15/before30/return60/IoU.5, then `diagnose_reentries.py --cache-dir --videos --predictions --out --debug-log`.

Original benchmark-source host suite:487 passed/7 skipped. Publication branch after first main reconciliation:562 passed/7 skipped; final reconciliation with main47cb8c4:598 passed/7 skipped on Apple M3 Pro Darwin arm64 CPU. Pre-commit presentation hook and whitespace checks required before commit.


## 2026-11-21 — six paired F3 CNN runs on actual Pi

Hardware: Raspberry Pi5 + Hailo8, existing HailoRT4.23, Python3.13.5, OpenCV4.10.0 CPU CNN backend (ORT absent), NumPy2.2.4/SciPy1.18.1, OpenCV4threads/OpenBLAS1. Full report/provenance: [CNN_PI_AB.md](CNN_PI_AB.md). Actual inference, no caches/rendering/training; both64/500 HEFs × easy511/medium713/hard1375 decoded frames. Same frozen F3 epoch2 ONNX/card, Fara-val threshold0.17765314877033234, Ggate0.5/max20, detector admission0.05 on BOTH sides, cameraOFF/OpenCV/async4/cloudOFF. Only classifier gating changes; no threshold or per-video tuning.

Independent baseline_eval.py rescoring gives pooled IDF1/MOTA/switches/IDs:64OFF **0.738428/0.753547/9/12**,64ON **0.740576/0.754103/10/12**;500OFF **0.800330/0.749374/9/12**,500ON **0.730255/0.748818/10/13**. Hard500 IDF1 **0.760902→0.635514**. With500, false positives487→479 but misses405→414; rejected candidate counts are not automatically false-positive removals. The tiny64 gain adds a switch and remains below500OFF. Retain one global500HEF/CNNoff default, including the existing selected full hard backup. Fara-val patch rejection and prior832-cache metrics are not substituted for this paired actual-video result.

CNN-on actual complete-loop FPS easy/medium/hard:64HEF **70.86/64.89/56.56**,500HEF **73.32/66.42/55.87**. CPU CNN mean ms/frame:64 **2.28/3.96/5.65**,500 **2.25/3.61/5.80**. Zero capped boxes, all six complete, every output six-column/finite/in-bounds/unique-frame-ID, hashes and exact metadata retained externally. Board48.8→78.5C, sampledflags0xe0000(currentbitsclear); finite sequential tests, no paired-cold-start or sustained claim. mAP@50 not measured; three reused practice clips cannot establish independent generalization.

## 2026-11-21 — Close-crossing motion history A/B

Hardware: AMD EPYC 9V74 80-Core Processor, hosted Linux x86_64 CPU,
Python 3.12.14. Synthetic tracker-only evaluation: 780 paired cases,
1,560 tracker runs / 180,440 processed frames. End-to-end FPS and mAP@50:
not measured. IDF1/MOTA are equal-run means; ID switches are totals.
Baseline is audit commit `de15ef79`; report and source hashes:
[docs/CROSSING_MOTION.md](CROSSING_MOTION.md), raw
[crossing_motion_results.json](crossing_motion_results.json).

Equal-run mean IDF1 across all thirteen scenarios: development 0.756102 →
0.772080; fresh seeds 0.759921 → 0.772216. The scenario mix is synthetic.

Development seeds 0–9:

| Scenario (30 runs each) | IDF1 before → after | MOTA before → after | ID switches before → after | IDF1 better / worse runs |
|---|---:|---:|---:|---:|
| clean_linear | 0.991191 → 0.991191 | 0.982536 → 0.982536 | 0 → 0 | 0 / 0 |
| noisy_linear | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| crossing | 0.756591 → 0.810033 | 0.648871 → 0.651299 | 16 → 4 | 5 / 0 |
| random_misses | 0.735652 → 0.735777 | 0.528431 → 0.528616 | 0 → 0 | 1 / 0 |
| one_second_gap | 0.783406 → 0.783406 | 0.590751 → 0.590751 | 0 → 0 | 0 / 0 |
| abrupt_turn | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| exact_camera_pan | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| clutter | 0.817125 → 0.826059 | 0.654942 → 0.659083 | 42 → 3 | 2 / 0 |
| dense_crossing | 0.326214 → 0.386340 | 0.166072 → 0.177260 | 612 → 449 | 17 / 8 |
| right_angle_turn | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| same_direction_overtake | 0.684832 → 0.729166 | 0.646649 → 0.648231 | 32 → 20 | 7 / 3 |
| stop_restart | 0.824190 → 0.824190 | 0.651450 → 0.651450 | 0 → 0 | 0 / 0 |
| crossing_turn | 0.613357 → 0.654121 | 0.645648 → 0.647003 | 32 → 26 | 4 / 3 |

Fresh seeds 100–109, source frozen before evaluation:

| Scenario (30 runs each) | IDF1 before → after | MOTA before → after | ID switches before → after | IDF1 better / worse runs |
|---|---:|---:|---:|---:|
| clean_linear | 0.991191 → 0.991191 | 0.982536 → 0.982536 | 0 → 0 | 0 / 0 |
| noisy_linear | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| crossing | 0.790441 → 0.816514 | 0.634576 → 0.636233 | 8 → 0 | 3 / 0 |
| random_misses | 0.732162 → 0.732162 | 0.520485 → 0.520485 | 0 → 0 | 0 / 0 |
| one_second_gap | 0.774192 → 0.774192 | 0.573342 → 0.573342 | 0 → 0 | 0 / 0 |
| abrupt_turn | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| exact_camera_pan | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| clutter | 0.814533 → 0.816400 | 0.633919 → 0.635956 | 22 → 0 | 1 / 0 |
| dense_crossing | 0.326584 → 0.374619 | 0.162263 → 0.168267 | 533 → 432 | 21 / 8 |
| right_angle_turn | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| same_direction_overtake | 0.706104 → 0.751203 | 0.631155 → 0.632249 | 28 → 20 | 6 / 2 |
| stop_restart | 0.816514 → 0.816514 | 0.636233 → 0.636233 | 0 → 0 | 0 / 0 |
| crossing_turn | 0.661202 → 0.699960 | 0.630461 → 0.631534 | 24 → 18 | 3 / 0 |

Tracker-only timings on the same hardware (first ten frames excluded):

| Fresh-seed scenario | Mean step ms, before → after | Mean of per-run p95 ms, before → after |
|---|---:|---:|
| crossing | 0.472 → 0.603 | 0.608 → 0.853 |
| dense_crossing | 0.660 → 1.064 | 0.863 → 1.446 |
| same_direction_overtake | 0.473 → 0.666 | 0.619 → 0.933 |

Validation: 203 targeted tests passed (37 new); full suite 404 passed,
3 failed, 3 skipped. Failures: absent Ultralytics in two config tests;
existing cloud timing guard at 3.965 ms versus <2 ms. Three Torch tests skipped.
The same failure classes occurred in the baseline audit.

Limits: no real detections, Pi or end-to-end validation. All fresh dense runs
still switch IDs; 8 dense and 2 overtaking fresh runs worsen in IDF1. The
largest fresh regression is overtaking, 18.25 FPS, seed 104:
0.784404 → 0.458716. The change remains proposed for lead review.

## 2026-11-21 — L4 three-frame CNN completion and export-reference check

Hardware: NVIDIA L4 Colab, PyTorch 2.14.1+cu130, OpenCV 4.14.0 and ORT 1.32.0. Twenty epochs completed; the original criterion selected epoch 2. Fara validation only: 52,768 patches, AUC 0.9402533823, positive recall 0.980063675, negative rejection 61.749545%, frozen threshold 0.17765314877033234. These are patch metrics, not practice false alarms or tracking metrics. No detector retraining or Mac training occurred.

The original CPU-ONNX/GPU comparison failed at 0.000843435525894165. Export-only recovery preserved the exact selected weights and ONNX bytes. Full-validation maximum differences: CPU PyTorch/OpenCV 5.543231964e-6; CPU/default CUDA 0.00084349513; CPU/IEEE CUDA 2.05636e-6. A static batch-16 ORT subset of 512 patches differed from CPU PyTorch by at most 2.563e-6. The original 1e-4 safeguard remains, using a matching CPU reference. Details and hashes: [CNN training/export results](CNN_COLAB_RESULTS.md).

Independent Mac arm64 CPU cached-832-YOLO box evaluation across all three practice clips: rule A had 3,233 TP / 1,039 FP / F1 0.8219; fixed G had 3,253 TP / 1,321 FP / F1 0.7964. G removed 9.3359% of the exact baseline FPs but admitted additional low-confidence boxes; patch validation does not establish net practice FP improvement. The unchanged-threshold [actual Pi pairing](CNN_PI_AB.md) separately measured pooled IDF1 0.800330033 off versus 0.730254997 on with the 500-entry HEF. Retain the global CNN-off configuration.

The one-frame Colab ablation continues with its own Fara-validation operating point; final results remain pending. CPU-reference export and fresh-session mining guards pass 413 tests, 4 skipped, on Mac arm64 CPU (5.06 s), without any training on the Mac.

## 2026-11-21 — Current-main fixed cached motion check
Darwin arm64 CPU, mainf952e777, same three existing832 caches/cameraoff/defaultconfig except motionweight0 vs2: all three six-column outputs byte-identical; pooled IDF1 .780363944/MOTA .772461752/7switches/10predIDs, easy/medium/hardIDF1 .901320/.955959/.663126. No detector inference, parameter fitting or training. Tracker-only means .145/.169ms are sequential finite replay measurements, not pipelineFPS. Current-main Pi/Hailo performance remains unmeasured; earlier HEF results belong to the frozen older tracker. See docs/MAIN_TRACKER_VALIDATION.md. Host suite406passed4skipped.

## 2026-11-21 — isolated actual Pi motion-default adoption gate

Hardware: actual Pi5/Hailo8, HailoRT4.23, Python3.13.5, NumPy2.2.4/OpenCV4.10.0/SciPy1.18.1; OpenCV4threads/OpenBLAS1. New copied stage preserves the validated runtime, replacing ONLY skytrack.py with mainf952e77; all source manifests verified. Original F1 stage is asserted unchanged before/after every run. Fixed cal500HEF/CNNoff/cameraOFF/cloudOFF/OpenCV/async4/no render, no B960 or cached detections, no parameter/per-video tuning. Full report: [PI_MAIN_MOTION_AB.md](PI_MAIN_MOTION_AB.md).

Actual six complete runs compare match_motion_weight0 versus existing default2 across easy511/medium713/hard1375 decoded frames. Weight0 reproduces old500OFF MOT **byte-exact on all3**; independently scored pooled IDF1 **0.800330033**, MOTA **0.749374131**, **9 switches**,12IDs. Weight2 leaves easy/medium byte-exact but changes hard: pooled IDF1 **0.778663734**, MOTA **0.749652295**, **8 switches**,12IDs; hard IDF1 **0.760901519→0.722331048**. Hard switches5→4, misses351→350 andFP421→422. Retain all tradeoffs; fewer switches does not establish better stable identity. Root owns a separate minimal default-only gate change; this report changes no tracker code or defaults.

Complete-loop FPS easy/medium/hard:weight0 **83.08/83.06/73.48**,weight2 **82.13/83.04/73.79**. Queued frame-read→write p95ms:weight0 **49.14/49.18/78.12**,weight2 **50.70/49.65/77.44**. All outputs six-column finite/integer IDs/positive/in-bounds/no duplicate frame-ID; full frame counts retained, model/video/source/config hashes saved. Sampled flags0xe0000, final75.7C/currentbitsclear; finite sequential checks, no sustained or mAP claim. This validates the isolated tracker substitution only, not the whole current-main pipeline nor independent generalization; new runtime-cleanup integration still needs separate validation. Original F1 stage and selected global500/CNNoff backup remain unchanged.

## 2026-11-21 — Motion deployment gate preserves baseline
Darwin arm64 CPU existing suite413passed4skipped after restoring defaultmotionweight0 and making the existing feature benchmark/tests explicitly select2. New default reproduces all3 previous explicit0 cached832MOTs byte for byte. Small existing crossing CLI smoke (30FPS,seed8,one scenario) still exercises opt-in2 and gives2→0switches; this is a smoke, not a new synthetic generalization study. Source change is the default field only; actual Pi evidence remains the separate six-run tracker substitution in docs/PI_MAIN_MOTION_AB.md, not an integrated-runtime hardware claim.

## 2026-11-21 — PR23 runtime failure correctness

Hardware: Mac Darwin arm64 CPU, Python 3.13; no Hailo device execution or training.
Reproduced the failed-wait handle loss, masked primary exception and unsafe context
release using an asynchronous fake runtime. New regressions retain strong references
to the job, input array and configured context until successful completion; reject
reuse/new detector opens during retention; and fence after forced shutdown before
closing native contexts. A shared-deadline simulation verifies HailoRT 4.23's
potential double-timeout wait cannot multiply the cleanup budget by slot count.

Decoder reproduction: FFmpeg 7.1 differed from OpenCV's compressed-video pixels by
one intensity level; FFmpeg 9.0 rejected removed -vsync in pipeline and benchmark
paths. Modern passthrough replaces it in both. Compressed fixture allows only that
one-level rounding difference; an independent random lossless BGR/FFV1 fixture
still requires exact pixels, order and separately owned arrays. A 2 MiB stderr
burst is drained with at most 16 KiB retained and 2000 diagnostic bytes reported.
Other tests cover partial frames, descendant-held stderr, a trickling-frame absolute
deadline, terminate/kill timeout and preservation of the primary exception.

Full unchanged-base repository suite with each actual FFmpeg binary: **312 passed,
2 skipped** (one existing pandas warning). The scope is runtime correctness; no
new FPS, IDF1, MOTA or mAP measurement. Initial cleanup retains native owners when
fences remain unresolved; no successful-release claim is made. Native SDK timeouts
must be honored for the documented bounded waits. Original Pi models/results and
OpenCV/inference/tracker defaults are unchanged.

On Mac arm64, the integrated suite passed all 438 tests with FFmpeg 7.1 and all
438 again with FFmpeg 9.0. Two caller regressions first reproduced a locked
scratch file masking a cache error and a decoder shutdown failure overwriting
previous outputs. Both now pass. Native Hailo timeout behavior has fake-device
coverage. These host tests add no Pi speed or tracking measurement.

## 2026-11-21 — L4 one-frame CNN completed and backed up

Hardware: the same NVIDIA L4 Colab, PyTorch 2.14.1+cu130, OpenCV 4.14.0. The separate one-frame run completed 20 epochs, selected epoch 6 by the original validation criterion, and froze its own Fara-val threshold at 0.04738084226846695. Validation AUC 0.9337982769, overall recall 0.9801394785, negative rejection 54.5532646%; sequence-patch recall is 0.9677685950, so the overall target does not guarantee each recording group. The normal corrected trainer passed its CPU-reference export guard at 8.46386e-6; separately recorded training-GPU/CPU drift was 0.000592232. Timed training/export: 2102.652720447 s. No export recovery or retraining was needed.

Both static ONNX exports, card hashes, repeated-current-frame smoke and uint8 repeated-channel calibration were verified. Fresh CUDA-YOLO/CPU-CNN evaluation across 2,599 practice frames is separate from the older Mac cache stream: A TP3230/FP1020/F1 .8234544, G TP3249/FP1302/F1 .7976921, B1 TP3257/FP1427/F1 .7868100. Different .1 versus .05 admission rules prevent treating this as a causal tracking comparison; no threshold tuning occurred.

All model artifacts and the fresh 17-file evaluation were verified in real Drive; final sync at 15:43:48 UTC reported running=False, error=None, 107 verified uploads/updates. A real isolated API restore subsequently returned completed frames [3,1] and ready=True without training, uploads or background threads. Details: [CNN Colab results](CNN_COLAB_RESULTS.md). The [paired F1 Pi report](CNN_F1_PI_AB.md) owns hardware controls and scoring: 500-HEF IDF1 .800330033 off versus .800440105 on, one fewer false positive but identical 405 misses / 9 switches / 12 IDs. Retain CNN off globally; both hardware reports use the explicitly pinned older tracker.

## 2026-11-21 — Final actual-Pi validation and F1 ablation

Pi5/Hailo8 runtime4.23, cal500/CNNoff/cameraOFF/cloudOFF/OpenCV/async4, exact source9ea743d: easy/medium/hard headless82.299/83.275/75.601FPS; full hard720 record36.809FPS. All four MOT files byte-match old500OFF; pooled IDF1.800330033/MOTA.749374131/9switches/12IDs. Full1375frame720p30 backup locally decoded and visually checked. [Integrated provenance](PI_INTEGRATED_VALIDATION.md). Detector mAP not measured.

Six older-frozen-source F1 actual-Pi runs: 64 OFF/ON pooledIDF1.738427525/.738355218;500 .800330033/.800440105.500 loses exactly one FP (487→486), misses405/switches9/IDs12 unchanged; ON60.871–71.980FPS. Retain CNNoff globally. [F1 provenance and full metrics](CNN_F1_PI_AB.md); no blind generalization claim.

## 2026-11-21 — Balanced cloud scoring and necessity check

Hardware: hosted Linux x86_64 CPU, AMD EPYC 9V74 80-Core Processor,
Python 3.12.14, NumPy 2.5.5 / SciPy 1.18.1 / pandas 3.1.1 / motmetrics 1.4.0.
Detector mAP@50 and end-to-end FPS: **not measured**; these are cached/synthetic
tracker replays, not Pi inference measurements. Each cohort has 180 cases
across 12 scenarios and 9.4/18.25/30 FPS. Same-ID return and wrong-reuse counts
use different event populations; see the [full report](CLOUD_SCORING.md).

Development seeds 0–4, motion weight 0:

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7684 | 0.7704 | 0.6010 | 27 | 157/180 | 45 | 0.437 | 0.663 |
| legacy | 0.7302 | 0.7375 | 0.5993 | 89 | 95/180 | 38 | 0.699 | 1.105 |
| balanced_motion | 0.7553 | 0.7618 | 0.6004 | 43 | 141/180 | 67 | 0.620 | 1.007 |
| balanced_full | 0.7648 | 0.7686 | 0.6008 | 31 | 153/180 | 50 | 0.615 | 1.006 |
| kalman_gaussian | 0.7684 | 0.7704 | 0.6010 | 27 | 157/180 | 45 | 0.440 | 0.684 |

Fresh seeds 100–104, motion weight 0:

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.417 | 0.644 |
| legacy | 0.7339 | 0.7385 | 0.6016 | 81 | 100/180 | 56 | 0.664 | 1.066 |
| balanced_motion | 0.7607 | 0.7636 | 0.6028 | 37 | 143/180 | 65 | 0.582 | 0.949 |
| balanced_full | 0.7683 | 0.7696 | 0.6032 | 27 | 153/180 | 48 | 0.588 | 0.974 |
| kalman_gaussian | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.421 | 0.637 |

Fresh seeds repeated at motion weight 2 (not another independent dataset):

| Variant | Mean IDF1 | Pooled IDF1 | Mean MOTA | Switches | Same-ID returns | Wrong reuses | Mean tracker ms | Mean per-run p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.7753 | 0.7737 | 0.6035 | 19 | 161/180 | 37 | 0.484 | 0.721 |
| balanced_motion | 0.7607 | 0.7636 | 0.6028 | 37 | 143/180 | 65 | 0.653 | 1.024 |
| balanced_full | 0.7683 | 0.7696 | 0.6032 | 27 | 153/180 | 48 | 0.657 | 1.014 |

Total: 360 distinct synthetic sequences, 2,340 tracker replays, 360,360 frames.
On fresh cases full corrected cloud has four IDF1 regressions, zero gains,
eight fewer same-ID returns, 11 additional wrong reuses and 40.9% more
mean tracker time than off. Gaussian-control predictions equal off on all
360 development/fresh cases. All 540 motion-weight-2 predictions match their
weight-0 counterpart. Keep cloud off; real-cache/GT ablation remains pending.
All per-run metrics, seeds, prediction hashes and source hashes are in
[cloud_scoring_results.json](cloud_scoring_results.json).

Verification on this CPU: 131 focused tests passed; integrated-main full
suite 451 passed / six failed / three skipped. Two failures lack Ultralytics,
three lack Torch, and the existing cloud timing guard measures 4.023 ms against
2 ms. Timing failure reproduced before the change. No full-suite-green claim.

## 2026-11-21 — Optional re-entry appearance rejected for deployment

Hardware: Apple M3 Pro MacBook Pro, 18 GB, Darwin arm64 CPU; OpenCV4.10, four threads. Detection-cache replay only, no end-to-end FPS or mAP measured. Baseline vs short hold cal500: pooled IDF1 .800330/.779643, MOTA .749374/.754381, switches9/8, predicted IDs12/12, FP487/507, same-ID returns4/11 vs5/11. Appearance weight1: IDF1 .708196, MOTA .748818, switches11, IDs14, FP487, returns4/11. Retention60s and growing size gate produce no accuracy change. Frozen baseline retained; 832 and all component/global tables, both grouped directions and limits in [REENTRY_APPEARANCE.md](REENTRY_APPEARANCE.md). No independent identity-labelled extras found. Export raw error .00003618; 78.889ms/crop OpenCV forward; optional cal500 calls29/31/80 vs frozen0/0/0. Host443tests passed6skipped.

- 2026-11-21, round-two re-entry, Apple M3 Pro CPU/OpenCV4.10 four threads, cal500 cached replay: 29 configs; baseline/frozen4/11, IDF1 .800330, MOTA .749374, 9 switches, 12 IDs, 487 FP. Nearest m=.05 rank-only5/11 but IDF1 .778878; low .25/.35 IDF1 .575769/.636412; conditional size5 unchanged. Both LOGO directions select baseline. 112px OpenCV/PyTorch24.892/7.670 ms/crop, 224px68.413/19.737; 459 tests passed,6 skipped. docs/REENTRY_APPEARANCE.md.

## 2026-11-21 — Exact cal500 detection cache and return diagnosis

Hardware: capture on Raspberry Pi 5 + Hailo-8, existing Python 3.13.5 / OpenCV 4.10.0 / NumPy 2.2.4 / SciPy 1.18.1; replay and tests on Darwin arm64 CPU, Python 3.13 / NumPy 2.5.5 / SciPy 1.18.1. Global cal500 HEF, OpenCV async4, camera/CNN/cloud off, motion weight zero. No training or tuning.

Captured all 2,599 frames across three clips. Native capture MOT and Mac replay MOT each match the corresponding deployed integrated-main output byte for byte. External `cache_cal500/manifest.json` records the HEF, base/runtime commits, capture-source hashes and per-file SHA256. `READY` was created only after all three comparisons passed. Logging overhead means no new throughput benchmark is claimed; mAP not measured. Existing reference accuracy is unchanged by byte identity (pooled IDF1 0.800330, MOTA 0.749374, nine ID switches, 12 IDs).

The unchanged Case 2 protocol finds 11 GT returns: four same-ID, three without pre-exit IDs, one missed return and three changed IDs. Diagnostic replay is also byte-identical. Three pre-exit windows have no raw box at IoU0.5 (best overlap 0, 0, 0.2723); the missed return has two supporting boxes but no birth-score box. Easy's expected ID is rejected by size ratio 4.1835 above 3.0. Two hard returns choose cheaper lost IDs: 1.879645 versus 2.150110, and 0.586503 versus 0.595506. The latter restores an earlier identity but differs from the immediately pre-exit anchor; event scoring still counts it as failure. No lost-ID expiration caused these observed failures.

External `diagnosis.csv` has 11 rows; `diagnosis_evidence.json` preserves observations, states and confirmation options. Four extra caches have 526/748/1,891/3,929 frames but no identity GT; return counts are unknown, not zero. Both available dataset archives have only five-column YOLO detection annotations and no identity GT or video entries. No additional labeled held-out check was found. Easy/medium share a capture identifier.

Full host suite: 439 passed, eight skipped, one existing pandas warning. Pi worker finished and benchmark lock was independently confirmed free; sampled final temperature 48.3°C, current throttle bits clear. No dependencies installed or device rebooted. Task and reproduction commands are indexed in README.md.

## 2026-11-21 — Run1 saved BoT-SORT outputs; HEF preparation only

Source: Waleed's `runs/v8s_1024_ext12000_nosynth/results/`, six-column MOT; run1 label YOLOv8s/1024/ext12000/nosynth. Source case2 cache manifest identifies NVIDIA A100-SXM4-80GB, Ultralytics 8.3.253, confidence .10. Rescoring only on Darwin arm64 CPU (existing host environment); no detector inference/training/HEF compilation or Pi run. FPS, mAP and quantized accuracy: not measured here. These practice clips were tuned on; scores are not blind.

Scored with `scripts/baseline_eval.py --score-dir <run1-results> --videos <practice-root> --tracker configs/botsort_drone.yaml --imgsz 1024`; `scripts/case2/case2_benchmark.py` score-only path used `--baseline-pred <run1-results> --candidate-pred <run1-case2-botsort>`. GT: each easy/medium/hard sequence `gt/gt.txt`. IoU .5; return defaults gap15 / before30 / return60; no tracker replay or tuning. Pooled predicted IDs sum independent clip ID spaces.

- easy: IDF1 0.517306; MOTA 0.938650; IDsw 5; predicted IDs 7; same-ID returns 0/1.
- medium: IDF1 0.442548; MOTA 0.854005; IDsw 10; predicted IDs 13; same-ID returns 0/1.
- hard: IDF1 0.534144; MOTA 0.735294; IDsw 10; predicted IDs 19; same-ID returns 0/9.
- pooled: IDF1 0.509437; MOTA 0.806954; IDsw 25; predicted IDs 39; same-ID returns 0/11.

The separate downloaded case2/botsort outputs also score 0/11 returns but differ slightly in boxes/metrics; do not substitute their metrics for results/. Existing cal500 4/11 and 832 6/11 are SkyTracker references in REENTRY_APPEARANCE.md, not a paired run1 Pi comparison.

Downloaded 27 selected files outside git; skipped larger ONNX/unrelated datasets. Extracted 500 JPEGs, all decoded as 576×1024×3. Run1 ONNX passes onnx.checker: images [1,3,576,1024] → output0 [1,5,12096], opset11, six expected YOLOv8 head nodes. Metadata names class0 item. Compiler and Hailo runtime already support rectangular input and centered pad114; no runtime/compiler changes.

Notebook: notebooks/compile_hailo_334_run1.ipynb; same six-chunk DFC3.34 checksum/uv/Python3.10/OpenCV installation and CPU opt0/fast compile as existing launcher. Public artifact IDs + SHA256, pinned compiler source, mounted Drive logs/HAR/HEF persistence; SDK selected500 and completed500/500 evidence required before downloading drone_run1_576x1024.hef. Notebook not executed. Host suite: 487 passed, 7 skipped. Seven code cells parse; calibration assertions accept historical complete500 evidence and reject three wrong/incomplete logs.

Licences read locally: gdown MIT, onnx Apache-2.0, Ultralytics AGPL-3.0. DFC remains separately supplied/proprietary and requires vendor licence acceptance. Calibration/dataset redistribution rights not independently verified; no model/data committed.
- 2026-11-21 — Oracle detector ceiling, Apple M3 Pro CPU / Darwin arm64, Python 3.14; reused practice data, not blind. Default cal500 replay IDF1 0.800330, MOTA 0.749374, 9 IDSW, 12 IDs, 4/11 returns reproduced. L0: 0.867744 / 0.977191 / 7 IDSW / 10 IDs / 6/11. Five-seed pooled IDF1 means [min–max]: L1 .742279 [.471949–.846232], L2 .581949 [.501594–.656753], L3 .411993 [.324548–.477797], L2 misses alone .749235 [.712688–.782570], L2 FPs alone .627850 [.567196–.669699]. Complete MOTA/IDSW/IDs/DetF1 and per-video means/ranges: docs/ORACLE_TEST.md. End-to-end FPS and mAP@50 not measured. No source/default changes; 493 tests passed, seven skipped.


# Opt-in re-entry size gate — reused practice data, not blind

Hardware: Apple M3 Pro CPU, Darwin arm64. Existing Python environment; no training, installs, network, Pi access or commits. Base d7bdf47. Camera/CNN/cloud/motion/backfill OFF. End-to-end FPS and mAP@50 not measured.

`reentry_size_gate_mode="fixed"` (default) preserves the previous formula including optional legacy square-root growth. `growing` uses min(reentry_size_gate_max, size_ratio_gate × (1 + reentry_gate_growth × gap_seconds)); growth remains zero by default. Candidates: g03c5 = growth .3/s, cap 5; g06c6 = .6/s, cap 6; g10c6 = 1/s, cap 6. Size costs, confirmation, active matching, reachability, output schema and existing revival override are unchanged. The branch adds constant work to each existing re-entry pair; no new pairwise loop.

All results below are reused practice data, not blind. Noisy rows are pooled per seed, then arithmetic mean [min–max] across seeds 0–4. Returns keep the unchanged GT-defined denominator, eleven across all videos. Predictions remain six columns. All three ON variants produce identical MOT bytes for all 36 tested replay files.

| Variant / data | IDF1 | MOTA | IDSW | IDs | Returns /11 |
|---|---:|---:|---:|---:|---:|
| off / cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 |
| off / L0 | 0.867744 | 0.977191 | 7.0 | 10.0 | 6.0 |
| off / L1 | 0.742279 [0.471949–0.846232] | 0.918999 [0.917663–0.921001] | 10.0 [7.0–14.0] | 10.4 [10.0–11.0] | 5.8 [5.0–7.0] |
| off / L0+FPs-only | 0.627850 [0.567196–0.669699] | 0.570737 [0.568289–0.575800] | 11.6 [9.0–16.0] | 15.2 [14.0–16.0] | 4.0 [2.0–5.0] |
| g03c5 / cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 |
| g03c5 / L0 | 0.805622 | 0.976912 | 8.0 | 10.0 | 5.0 |
| g03c5 / L1 | 0.745577 [0.471949–0.862722] | 0.918943 [0.917663–0.920723] | 10.2 [8.0–14.0] | 10.2 [9.0–11.0] | 5.6 [5.0–7.0] |
| g03c5 / L0+FPs-only | 0.607208 [0.567196–0.656636] | 0.570626 [0.568289–0.575522] | 12.0 [10.0–16.0] | 15.0 [14.0–16.0] | 3.6 [2.0–5.0] |
| g06c6 / cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 |
| g06c6 / L0 | 0.805622 | 0.976912 | 8.0 | 10.0 | 5.0 |
| g06c6 / L1 | 0.745577 [0.471949–0.862722] | 0.918943 [0.917663–0.920723] | 10.2 [8.0–14.0] | 10.2 [9.0–11.0] | 5.6 [5.0–7.0] |
| g06c6 / L0+FPs-only | 0.607208 [0.567196–0.656636] | 0.570626 [0.568289–0.575522] | 12.0 [10.0–16.0] | 15.0 [14.0–16.0] | 3.6 [2.0–5.0] |
| g10c6 / cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 |
| g10c6 / L0 | 0.805622 | 0.976912 | 8.0 | 10.0 | 5.0 |
| g10c6 / L1 | 0.745577 [0.471949–0.862722] | 0.918943 [0.917663–0.920723] | 10.2 [8.0–14.0] | 10.2 [9.0–11.0] | 5.6 [5.0–7.0] |
| g10c6 / L0+FPs-only | 0.607208 [0.567196–0.656636] | 0.570626 [0.568289–0.575522] | 12.0 [10.0–16.0] | 15.0 [14.0–16.0] | 3.6 [2.0–5.0] |

LOVO: select ON growth/cap on the two training videos using cal500 pooled IDF1, then returns, then fewer switches, then declared order. All candidates tie on training in all folds, selecting .3/5 without using the held-out scores. Easy and medium are the same recording; these folds are correlated, not blind generalization. Table shows held-out scores; noisy cells are mean [min–max] over seeds. Per-fold return denominators are shown in the last cell.

| Held out / data | Chosen growth/cap | IDF1 OFF → ON | IDSW OFF → ON | IDs OFF → ON | Returns OFF → ON |
|---|---|---|---|---|---|
| easy / cal500 | .3 / 5 | 0.903306 → 0.903306 | 3.0 → 3.0 | 3.0 → 3.0 | 0.0 → 0.0 (/1) |
| easy / L0 | .3 / 5 | 0.911911 → 0.911911 | 3.0 → 3.0 | 3.0 → 3.0 | 0.0 → 0.0 (/1) |
| easy / L1 | .3 / 5 | 0.748816 [0.605481–0.923372] → 0.748816 [0.605481–0.923372] | 4.0 [3.0–5.0] → 4.0 [3.0–5.0] | 3.4 [3.0–4.0] → 3.4 [3.0–4.0] | 0.0 [0.0–0.0] → 0.0 [0.0–0.0] (/1) |
| easy / L0+FPs-only | .3 / 5 | 0.732762 [0.669474–0.776545] → 0.732762 [0.669474–0.776545] | 3.6 [3.0–6.0] → 3.6 [3.0–6.0] | 5.2 [5.0–6.0] → 5.0 [4.0–6.0] | 0.0 [0.0–0.0] → 0.0 [0.0–0.0] (/1) |
| medium / cal500 | .3 / 5 | 0.797732 → 0.797732 | 1.0 → 1.0 | 4.0 → 4.0 | 1.0 → 1.0 (/1) |
| medium / L0 | .3 / 5 | 0.991531 → 0.991531 | 0.0 → 0.0 | 2.0 → 2.0 | 1.0 → 1.0 (/1) |
| medium / L1 | .3 / 5 | 0.897599 [0.685024–0.962466] → 0.897599 [0.685024–0.962466] | 1.2 [0.0–2.0] → 1.2 [0.0–2.0] | 2.6 [2.0–3.0] → 2.6 [2.0–3.0] | 0.8 [0.0–1.0] → 0.8 [0.0–1.0] (/1) |
| medium / L0+FPs-only | .3 / 5 | 0.546503 [0.529199–0.567133] → 0.546503 [0.529199–0.567133] | 1.8 [1.0–4.0] → 1.8 [1.0–4.0] | 4.2 [4.0–5.0] → 4.2 [4.0–5.0] | 0.2 [0.0–1.0] → 0.2 [0.0–1.0] (/1) |
| hard / cal500 | .3 / 5 | 0.760902 → 0.760902 | 5.0 → 5.0 | 5.0 → 5.0 | 3.0 → 3.0 (/9) |
| hard / L0 | .3 / 5 | 0.801915 → 0.690524 | 4.0 → 5.0 | 5.0 → 5.0 | 5.0 → 4.0 (/9) |
| hard / L1 | .3 / 5 | 0.679495 [0.335407–0.791699] → 0.685410 [0.335407–0.799481] | 4.8 [3.0–8.0] → 5.0 [3.0–8.0] | 4.4 [4.0–5.0] → 4.2 [4.0–5.0] | 5.0 [4.0–6.0] → 4.8 [4.0–6.0] (/9) |
| hard / L0+FPs-only | .3 / 5 | 0.619062 [0.540324–0.672443] → 0.581723 [0.540324–0.647108] | 6.2 [4.0–9.0] → 6.6 [5.0–9.0] | 5.8 [5.0–6.0] → 5.8 [5.0–6.0] | 3.8 [2.0–5.0] → 3.4 [2.0–4.0] (/9) |

Timing: off 0.155013 [0.153307–0.156673] ms/frame; g03c5 0.154735 [0.153150–0.156919] ms/frame; g06c6 0.155146 [0.153147–0.157415] ms/frame; g10c6 0.154777 [0.152988–0.158020] ms/frame. Five paired complete cal500 passes after one warmup pass, alternating variant order. Each value is the mean across five pooled all-frame means [min–max]. Only tracker.step is timed; no cache reading, writing, scoring, detector, decoding or stabilization. These CPU differences are too small to establish a speed change.

OFF compatibility: all 36 replay MOTs match the frozen pre-change source byte for byte; all three cal500 MOTs also match supplied deployed output files. Tests include a pre-change synthetic MOT SHA256 golden, linear gap growth, short gaps, absolute cap, unchanged accepted-pair cost, zero growth, legacy square-root behavior and invalid configuration.

Target evidence: at L0 easy frame 437, ratio 4.707797 becomes eligible but its cost 3.267648 exceeds both reuse threshold 2.6 and competitor cost 2.293052. At hard frame 931, the growing trajectory admits ratio 3.072819 but cost 3.198595 remains above 2.6; earlier identity history already differs. Thus gate relaxation alone does not repair either target. Edge truncation was considered but no size correction was added: clipping can bias both the stored size and its cost, which this isolated gate change does not repair. Instrumented MOTs match corresponding uninstrumented files.

Verdict: keep OFF. No cal500 IDF1 or return improvement; L0 drops from .867744/6 returns to .805622/5, the hard LOVO fold regresses on L0 and FPs-only, and mean L1 returns decline despite slightly higher mean IDF1. This fails the requested default rule.

Validation on Apple M3 Pro CPU, Darwin arm64: 506 passed, seven skipped (full python -m pytest -q); 13 new focused tests. Evidence: .agent/out/{provenance,original,off,g03c5,g06c6,g10c6,lovo,timing,gate_evidence}.json, pytest.txt, caches and MOT directories. Reproduce with scripts/eval_sizegate.py --cache-dir "$CAL500_CACHE" --videos "$PRACTICE_ROOT" --out .agent/out --variant PHASE; run prepare, original, off, g03c5, g06c6, g10c6, lovo, timing in order. Original source is captured locally via git show, never fetched.
## 2026-11-21 · Opt-in continuity · reused practice data, not blind

Hardware: Apple M3 Pro CPU, Darwin arm64. All numbers: reused practice data, not blind.

Mean [min–max] across seeds 0–4; pooled per seed. Returns denominator 11.

| Variant | Dataset | IDF1 | MOTA | IDSW | IDs | Returns /11 | tracker ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|
| off | cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 | 0.159 |
| off | L0 | 0.867744 | 0.977191 | 7.0 | 10.0 | 6.0 | 0.140 |
| off | L1 | 0.742279 [0.471949–0.846232] | 0.918999 [0.917663–0.921001] | 10.0 [7.0–14.0] | 10.4 [10.0–11.0] | 5.8 [5.0–7.0] | 0.137 [0.134–0.139] |
| off | L0+FPs-only | 0.627850 [0.567196–0.669699] | 0.570737 [0.568289–0.575800] | 11.6 [9.0–16.0] | 15.2 [14.0–16.0] | 4.0 [2.0–5.0] | 0.178 [0.177–0.180] |
| on | cal500 | 0.656391 | 0.729624 | 9.0 | 12.0 | 3.0 | 0.176 |
| on | L0 | 0.880090 | 0.980250 | 3.0 | 9.0 | 7.0 | 0.150 |
| on | L1 | 0.794431 [0.671577–0.849545] | 0.921780 [0.920723–0.923783] | 6.4 [3.0–9.0] | 9.6 [9.0–10.0] | 6.4 [5.0–7.0] | 0.151 [0.147–0.154] |
| on | L0+FPs-only | 0.650134 [0.600210–0.687638] | 0.572573 [0.570236–0.578025] | 8.4 [5.0–13.0] | 14.8 [14.0–16.0] | 4.8 [3.0–6.0] | 0.188 [0.186–0.189] |
| gentle | cal500 | 0.658089 | 0.742976 | 8.0 | 12.0 | 3.0 | 0.169 |
| gentle | L0 | 0.879933 | 0.979972 | 3.0 | 9.0 | 7.0 | 0.148 |
| gentle | L1 | 0.800131 [0.671577–0.849378] | 0.921613 [0.920445–0.923505] | 6.2 [3.0–9.0] | 9.6 [9.0–10.0] | 6.4 [5.0–7.0] | 0.150 [0.145–0.153] |
| gentle | L0+FPs-only | 0.645133 [0.600047–0.687566] | 0.572295 [0.569680–0.577747] | 8.8 [5.0–13.0] | 14.8 [14.0–16.0] | 4.8 [3.0–6.0] | 0.191 [0.188–0.195] |
| wide | cal500 | 0.656391 | 0.729624 | 9.0 | 12.0 | 3.0 | 0.173 |
| wide | L0 | 0.880090 | 0.980250 | 3.0 | 9.0 | 7.0 | 0.150 |
| wide | L1 | 0.794431 [0.671577–0.849545] | 0.921780 [0.920723–0.923783] | 6.4 [3.0–9.0] | 9.6 [9.0–10.0] | 6.4 [5.0–7.0] | 0.148 [0.146–0.150] |
| wide | L0+FPs-only | 0.650134 [0.600210–0.687638] | 0.572573 [0.570236–0.578025] | 8.4 [5.0–13.0] | 14.8 [14.0–16.0] | 4.8 [3.0–6.0] | 0.186 [0.185–0.187] |
LOVO: select free parameters using only two cal500 videos; score third. Easy and medium are the same recording, so folds are not independent.
final_test_sample_2_PXL_20261113_155046638_easy: gentle; OFF {'idf1': 0.9033063006862133, 'idsw': 3, 'ids': 3, 'returns': 0, 'total': 1}; selected ON {'idf1': 0.9464508094645081, 'idsw': 1, 'ids': 3, 'returns': 0, 'total': 1}.
final_test_sample_PXL_20261113_155046638_medium: gentle; OFF {'idf1': 0.7977315689981096, 'idsw': 1, 'ids': 4, 'returns': 1, 'total': 1}; selected ON {'idf1': 0.7952261306532663, 'idsw': 1, 'ids': 3, 'returns': 1, 'total': 1}.
test_6_hard_PXL_20261113_154422245_hard: on; OFF {'idf1': 0.7609015188633023, 'idsw': 5, 'ids': 5, 'returns': 3, 'total': 9}; selected ON {'idf1': 0.4899540062938756, 'idsw': 7, 'ids': 6, 'returns': 2, 'total': 9}.
Timing is tracker.step only; excludes detector, I/O, writing and stabilization. End-to-end FPS and mAP@50 not measured.
OFF vs pre-change source: all 36 requested cache/video MOT outputs byte-identical.

Paired warmed cal500 timing on Apple M3 Pro CPU, Darwin arm64: before 0.149430 [0.148659–0.151384]; off 0.150303 [0.148994–0.153950]; on 0.166317 [0.166097–0.166696] ms/frame. One full warmup/setting, five alternating-order full replays each; 2599 frames/repeat. ON vs OFF 10.65% tracker overhead.

Configuration: continuity="off" remains deployed default. Reference ON: continuity_reuse_frames=2, continuity_gate_growth=0.5; gentle=1/0.25; wide=3/1.0. The gate is base*(1+min(1,growth*completed_misses)); completed misses exclude the current assignment frame. Reuse requires strictly more than the configured completed missed frames and non-overlapping observed lifetimes. Size, speed, birth and confirmation gates are unchanged. A shared unmatched penalty avoids an unintended stale-versus-healthy active-ID preference. All variants were declared before scoring; three ON settings total, no subsequent search.

LOVO selection uses pooled cal500 training IDF1 on two videos, then returns, then fewer switches, then declared order; it only chooses among the three ON variants. The OFF control stays fixed. Easy/medium share a recording, so this is a weak reused-data check, not independent validation. Reported noisy ranges describe five seeds, not confidence intervals. Reference ON improves L0/L1 means and L0+FPs-only but still loses on real cal500; the best cal500 ON variant is gentle (0.658089 IDF1, 8 switches, 12 IDs, 3/11 returns), also below OFF.

Target evidence: L0 easy206/243 and hard19 switches disappear for all ON settings; hard1023 shifts to1024 rather than being fixed. Remaining ON L0 switches are easy437, hard931 and hard1024. Evidence: .agent/out/l0_switches.json. No size-gate, birth-confirmation or other recovery fix was added.

Verdict: KEEP OFF. Every tested ON setting lowers cal500 IDF1 and returns; LOVO medium/hard regress, despite oracle gains. No deployment change or claim of blind generalization.

Verification: 513 passed, 7 skipped (Python3.14 existing environment); twenty new continuity tests. The unit golden SHA256 comes from the pre-change tracker on a fixed synthetic trajectory; all 36 requested real/oracle cache-video outputs also match the pre-change source byte for byte with OFF. Six-column output retained. No added pairwise geometry or assignment solver call: continuity only masks/reduces the existing match matrix and adds a linear scan of active states to the existing reuse pool.

No network/git pull (user forbids network), installs, training, Pi access, new model/dataset/library, commit or push. Tracker-only timing; end-to-end FPS and mAP@50 not measured. Evidence generated under .agent/out/; .agent/summary.md is the requested handoff. Reproduction: python scripts/eval_continuity.py --cache-dir "$CAL500_CACHE" --oracle "$ORACLE_OUT" --videos "$PRACTICE_ROOT" --out .agent/out/eval --before .agent/out/skytrack_before.py . The --before source is the untouched working-tree skytrack.py saved before editing; provenance.json records input/source SHA256 hashes. Original caches are read-only.
## 2026-11-21 — Opt-in birth guard (reused practice data, not blind)

Hardware: Apple M3 Pro CPU, Darwin arm64; existing Python 3.14 environment. Camera correction/CNN/cloud/motion/backfill OFF. Frozen base d7bdf47; only birth_guard ON differs. No new dependency, model or dataset. End-to-end FPS and mAP@50 not measured.

ON movement thresholds: on005=.05, on010=.10, on020=.20 box lengths; movement evidence expires after one second. Seeds 0–4 are pooled across videos within each seed, then summarized as mean [min–max].

| Config | Dataset | IDF1 | MOTA | IDSW | IDs | Returns /11 |
|---|---|---:|---:|---:|---:|---:|
| off | cal500 | 0.800330 | 0.749374 | 9.0 | 12.0 | 4.0 |
| off | L0 | 0.867744 | 0.977191 | 7.0 | 10.0 | 6.0 |
| off | L1 | 0.742279 [0.471949–0.846232] | 0.918999 [0.917663–0.921001] | 10.0 [7.0–14.0] | 10.4 [10.0–11.0] | 5.8 [5.0–7.0] |
| off | L0+FPs-only | 0.627850 [0.567196–0.669699] | 0.570737 [0.568289–0.575800] | 11.6 [9.0–16.0] | 15.2 [14.0–16.0] | 4.0 [2.0–5.0] |
| on005 | cal500 | 0.598214 | 0.740473 | 9.0 | 13.0 | 6.0 |
| on005 | L0 | 0.870440 | 0.988317 | 7.0 | 10.0 | 7.0 |
| on005 | L1 | 0.784997 [0.662371–0.852966] | 0.936968 [0.935744–0.938526] | 9.0 [8.0–11.0] | 10.0 [9.0–11.0] | 7.0 [6.0–8.0] |
| on005 | L0+FPs-only | 0.674006 [0.634481–0.739021] | 0.679944 [0.658971–0.743533] | 10.0 [9.0–12.0] | 12.2 [12.0–13.0] | 5.8 [5.0–7.0] |
| on010 | cal500 | 0.598214 | 0.740473 | 9.0 | 13.0 | 6.0 |
| on010 | L0 | 0.870440 | 0.988317 | 7.0 | 10.0 | 7.0 |
| on010 | L1 | 0.784997 [0.662371–0.852966] | 0.936968 [0.935744–0.938526] | 9.0 [8.0–11.0] | 10.0 [9.0–11.0] | 7.0 [6.0–8.0] |
| on010 | L0+FPs-only | 0.674244 [0.635672–0.739021] | 0.681001 [0.658971–0.743533] | 10.0 [9.0–12.0] | 12.2 [12.0–13.0] | 5.8 [5.0–7.0] |
| on020 | cal500 | 0.598214 | 0.740473 | 9.0 | 13.0 | 6.0 |
| on020 | L0 | 0.870440 | 0.988317 | 7.0 | 10.0 | 7.0 |
| on020 | L1 | 0.784997 [0.662371–0.852966] | 0.936968 [0.935744–0.938526] | 9.0 [8.0–11.0] | 10.0 [9.0–11.0] | 7.0 [6.0–8.0] |
| on020 | L0+FPs-only | 0.674244 [0.635672–0.739021] | 0.681001 [0.658971–0.743533] | 10.0 [9.0–12.0] | 12.2 [12.0–13.0] | 5.8 [5.0–7.0] |

LOVO selects movement threshold using the two training videos’ pooled cal500 IDF1, then training returns, then a prespecified .10/.05/.20 tie preference. All three thresholds tie in every training fold. Held-out cal500 results:

| Held out | Chosen movement boxes | cal500 OFF → ON IDF1 | IDSW | IDs | Returns |
|---|---:|---:|---:|---:|---:|
| easy | 0.1 | 0.903306 → 0.905707 | 3 → 3 | 3 → 3 | 0/1 → 0/1 |
| medium | 0.1 | 0.797732 → 0.557704 | 1 → 2 | 4 → 4 | 1/1 → 1/1 |
| hard | 0.1 | 0.760902 → 0.495092 | 5 → 4 | 5 → 6 | 3/9 → 5/9 |

Easy and medium are the same recording; folds are dependent and all data are reused practice data, not blind. Per-seed held-out results for every dataset are in [.agent/out/lovo.json](../.agent/out/lovo.json).

Tracker-only timing, five interleaved whole-cal500 replays, mean [min–max]: before 0.157705 [0.152670–0.174900]; off 0.157383 [0.153005–0.169615]; on 0.156512 [0.154642–0.159835] ms/frame. Excludes detection, decoding, stabilization, cache I/O and MOT writing; differences fall within run variability and do not establish a speed gain.

Verdict: KEEP OFF. cal500 IDF1 falls despite returns4/11→6/11; medium/hard LOVO IDF1 regress. L0 and mean L1 improve, but L1 seed2 falls .750326→.727638. Hard L0 988→1015 becomes same-ID after reuse at986; 1314→1341 remains no-ID-before-exit because every lost ID fails the existing size-ratio gate at1314. No wider-gate fix was added. The static guard defers genuinely hovering new drones as well as branches; confirmed IDs are never retracted.

OFF matched frozen MOT bytes for all36 cache/sequence pairs plus a pre-change synthetic SHA256 fixture. Full host suite509passed,7skipped;16new tests. [Handoff](../.agent/summary.md), [full report](../.agent/out/report.md), per-variant JSON/MOT, target diagnostics, input hashes, source hashes and timing evidence remain under .agent/out/. No commits, installs, network, training or Pi access.

- 2026-11-21 combined tracker fixes — Apple M3 Pro CPU, Darwin arm64; reused practice data, not blind: cal500 OFF/continuity+birth/all IDF1 .800330/.699318/.699318, MOTA 0.749374/0.710709/0.710709, IDSW9/11/11, IDs12/11/11, returns4/11 each; best combo combo_0_wide_0.1, LOVO has regressions, all flags KEEP OFF; tracker ms/frame OFF 0.159749 [0.157993–0.163545] vs best ON 0.178037 [0.176461–0.179684]; end-to-end FPS/mAP@50 not measured; 545 tests passed,7skipped;36 OFF MOTs byte-identical. Full evidence: [TRACKER_FIXES.md](TRACKER_FIXES.md), external report and JSON.

## 2026-11-21 — Visible ID retention after brief detector gaps

Hardware: AMD EPYC 9V74 80-Core Processor, Linux x86_64 hosted CPU, Python 3.12.14. No detector, Hailo or Pi run; end-to-end FPS and mAP not measured. Source integrated with main09fd933; frozen comparison1b6432f. Report: [VISIBLE_ID_RETENTION.md](VISIBLE_ID_RETENTION.md); raw per-case evidence: [visible_id_results.json](visible_id_results.json).

| Run | Cases per mode | Mean IDF1 off → on | Mean MOTA off → on | Switches off → on | Limits |
|---|---:|---:|---:|---:|---|
| Development seeds200–201, 17 synthetic scenarios | 102 | .742325 → .761748 | .663449 → .663297 | 146 → 125 | Eight improvements, two regressions; no subsequent parameter search. |
| Fresh seeds300–309, 17 synthetic scenarios, 9.4/18.25/30FPS | 510 | .764000 → .782362 | .691677 → .691997 | 754 → 516 | 36 improved, seven worse; misses23084→23152, FP rows16068→16055. |
| Fresh existing 13-scenario subset | 390 | .779804 → .780451 | .633798 → .634605 | 634 → 436 | Mean IDF1 gain is small; all seven regressions are dense crossings. |
| Fresh four constructed gap scenarios | 120 | .712637 → .788576 | .879783 → .878520 | 120 → 80 | Main mean-IDF1 gain comes from the stationary/parallel regression cases. |
| Exact stationary short-gap fixture, 30FPS | 1 | .484127 → .939759 | .893939 → .886364 | 2 → 0 | Three extra misses during reconfirmation; synthetic detector/GT, not real footage. |

Fresh cohort: 1,530 replays /150,690 frames across frozen/off/on. Main integration reran that same cohort; all1,530 MOT hashes match the pre-integration run. Default-off matches pinned main on510/510 cases. Worst on-mode loss: dense/FPS18.25/seed302, IDF1 .476658→.339066, switches4→6. Host benchmark timing includes output hashing and was not isolated; no performance adoption claim.

Validation on this CPU: 36 new tests pass; expanded tracker/diagnostic suite311 passed/one skipped; integrated full suite583 passed/four skipped/six failures. The six failures are two missing-Ultralytics imports, three missing-Torch imports and the existing cloud <2ms timing assertion; the same failures reproduce on unchanged main09fd933 (547 passed/four skipped). Real cal500 data and Pi access unavailable; defaults remain off. Paired cache runner validates original baseline MOT bytes, reports every official switch with costs/gates and checks instrumentation does not change output.

## Re-entry edge evidence: same-edge bonus and size gate (2026-11-21, Almoez)

**Change:** `SkyTracker` records the image edges touched by a track's last box before it is lost (`exit_edges`) and by a candidate's boxes while tentative (`entry_edges`), with `edge_margin_px` 4. A shared edge lowers the re-entry cost by `edge_same_bonus` 1.0 and widens the size gate to `edge_same_size_gate` 5.0. New defaults; `edge_margin_px=0` restores the previous tracker byte for byte.

**Why:** per-return diagnosis of the 11 Case 2 returns on exact cal500 detections. Two tracker-caused failures were fixable: easy drone 2 left and came back through the right edge, but its last box was cut by the border (size ratio 4.18 > gate 3.0), so a ghost ID won. In the hard video, drone 1 left through the bottom-left corner and returned through the bottom edge, but a false-alarm ID lost mid-image was cheaper (1.880 vs 2.150); the next return inherited that error. The other four failures are detector misses (three with no box before the exit, one return never confirmed), which tracking cannot fix.

**Cache study** (`scripts/study_reentry_edge.py`, `configs/reentry_edge_study.json`): exact cal500 caches captured on the Pi with `--dump-detections` at main 1b6432f, whose Mac replay is byte-identical to the Pi MOT, replayed on Mac arm64. Simulations use perfect gt boxes plus 8 noisy seeds of `bench_idlayer_gt.DetectorNoise`, 99 returns in total.

| Config | Cache IDF1 / MOTA / IDSW / IDs | Same-ID returns | Sim mean IDF1 (perfect) / IDSW / same-ID |
|---|---|---|---|
| Previous (edge off) | 0.800330 / 0.749374 / 9 / 12 | 4/11 | 0.6336 (0.868) / 123 / 48/99 |
| Same-edge bonus 0.5–2.0, no size gate | 0.810231 / 0.749930 / 7 / 12 | 6/11 | 0.6235–0.6302 / 120–121 / 50/99 |
| **Bonus 1.0 + same-edge size gate 5 (new default)** | **0.817932 / 0.750209 / 6 / 12** | **7/11** | **0.6450 (0.890) / 111 / 59/99** |
| Bonus 1.0 + gate 8 | identical to gate 5 | 7/11 | identical |
| Uncut-size comparison only | 0.714246 / 0.749652 / 8 / 12 | 5/11 | 0.6062 / 120 / 51/99 |
| Mismatch penalty 0.5 (± bonus) | 0.718097 / 0.749374 / 9 / 14 | 5/11 | 0.5908–0.5910 / 128–130 / 43–44/99 |

- Margin 2, 4 and 8 px give identical cache results. Bonus 0.5 with gate 5 does not fix the easy return.
- **Leave-one-video-out:** selecting on two videos never picks the previous tracker, and the held-out video is never worse. Easy is unchanged; medium is unchanged; hard improves from 3/9 to 5/9 same-ID and IDF1 0.761 → 0.779.
- Tracker cost on Mac arm64: 0.143 vs 0.134 ms/frame.

**Actual Pi validation:** Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13.5, OpenCV 4.10.0. Source `git archive` of 6563bd1 (archive SHA256 `4eca57f98e82d31d51875d1d60b4dbd316a7ad5a12d157dc893c2e887087be0a`); cal500 HEF `91c09121…`; the same verified practice videos. Settings: OpenCV decoder, 4 async slots, camera correction, CNN and cloud off, motion weight 0, `cv2.setNumThreads(4)`, OpenBLAS 1 thread. The shared benchmark lock was held, and each run started at about 60 °C or below.

| Run | Frames | FPS median [range] | Latency p50 / p95 (median) |
|---|---|---|---|
| Easy, headless ×3 | 511 | 83.17 [82.44–83.39] | 47.9 / 48.9 ms |
| Medium, headless ×3 | 713 | 82.50 [82.41–83.49] | 48.3 / 49.7 ms |
| Hard, headless ×3 | 1375 | 74.15 [73.57–74.20] | 49.1 / 77.1 ms |
| Hard + 720p radar recording | 1375 | 36.44 | 99.2 / 143.9 ms |

- All 10 runs exited 0 with empty stderr, decoded every frame and wrote valid six-column MOT. The three repeats per clip are byte-identical, the recorded hard MOT equals the headless one, and all equal the Mac cache replay.
- Scores: pooled **IDF1 0.817932, MOTA 0.750209, 6 switches**, 12 IDs, 487 FP, 405 misses. Easy / medium / hard IDF1 is 0.938241 / 0.797732 / 0.778540.
- Case 2 (gap ≥ 15, before 30, return 60, IoU 0.5): **7/11** same-ID (easy 1/1, medium 1/1, hard 5/9), vs 4/11 on the main 1b6432f Pi run.
- Speed is unchanged against that run (83.53 / 82.83 / 74.06 headless, 36.87 recorded) within repeat noise. Peak temperature was 78.5 °C; throttle flags stayed `0xe0000` (historical bits only).
- Limits: only 11 real returns, all from practice clips already used in design; the four remaining failures need better detection, not tracking.

## Demo integration follow-up

Main `0ab60d8e302d7df017b6c5dbc37c4af2be8ea797` adds demo utilities and changes the shared presentation log. Those changes are integrated and the log conflict is resolved. Tracker, benchmark, diagnostic and regression-test source hashes are unchanged from the tested `09fd933` integration; no synthetic remeasurement was needed. On the same AMD EPYC 9V74 Linux CPU, the combined full suite gives **593 passed, four skipped, eight failures**; unchanged main gives **557 passed, four skipped, the same eight failures**. Four tests require missing Ultralytics (including two new demo tests), three require missing Torch, and one is the unchanged cloud timing budget. The 36 new tests still pass. No unrelated code or test threshold was changed.

## Run1 confidence diagnosis and controlled recompile — 2026-11-21

Hardware: Apple M3 Pro CPU/ONNX Runtime1.32.0 for matched inference and cache scoring; original and fresh actual inference on Raspberry Pi5 + Hailo8/HailoRT4.23. Supplied detector cache manifest names NVIDIA A100-SXM4-80GB (the summary names Linux x86_64). Reused practice clips: not blind. Full procedure, primary sources, exact compiler checksum/recompile command and limitations: [RUN1_HEF_DIAGNOSIS.md](RUN1_HEF_DIAGNOSIS.md).

Twenty evenly sampled frames per clip (60 total), same runtime RGB letterboxing, ONNX /255 exactly once: raw score.05 F1 ONNX .911392 (72TP/8FP/6FN), Pi .928105 (71/4/7), supplied reference .935065 (72/4/6). At common score.1, .935065/.945946/.935065. At .5, ONNX/reference retain70 true positives each, Pi only5. Across75 matched ONNX/Pi boxes, median IoU .939443 and median scores .819878/.348907. Easy frame1 ONNX/reference/nativeHEF scores .842881/.838585/.388070; raw Pi NMS already contains the depressed value before Python decode. This isolates confidence damage in the converted artifact/Hailo execution, not loss of localization or Python score scaling.

All-frame raw cache counts on the same data (IoU.5; distinct from MOT output F1):

| Detector/hardware | Cutoff | TP | FP | FN |
|---|---:|---:|---:|---:|
| run1/Pi5+Hailo8 | .05 | 3082 | 201 | 513 |
| run1/Pi5+Hailo8 | .1 | 2938 | 62 | 657 |
| run1/Pi5+Hailo8 | .5 | 238 | 0 | 3357 |
| reference/A100 | .1 | 3161 | 415 | 434 |
| reference/A100 | .5 | 3002 | 63 | 593 |

Pi raw F1 at .05 is .896191, versus emitted tracking-box F1 .477037. The deployed hi/birth.5 confirmation contract explains the severe downstream recall loss. All500 calibration frames are576x1024 RGBuint8,0..255 and byte-identical after loading; one /255 in actual saved script/HAR. HEF metadata is576x1024x3/one class; NMS actual config .05/.6/max50 and CPU engine, not on-chip. No mismatch in geometry, colors, normalization or class assumption was found.

Actual Colab log confirms all500 calibration entries, opt0/compression0 and skipped bias correction/Adaround/QAT. Saved quantized class ranges are .886483/.907870/.863407, so their bounds alone do not establish the precise failing internal layer. Patch adds the documented resolved-class-head `force_range_out=[0.0,1.0]` constraint and a renamed-head/rectangular regression test. Fresh quantization and compilation are required; recovery remains unmeasured. First rebuild isolates range-only with the same opt0/fast flags; if still poor, test opt2 separately on compatible GPU x86 Linux. Old cal500 also used opt0, so opt0 alone is not a proven cause. No local compilation or training.

Fresh full existing-HEF runs, publication-branch defaults, four async slots, OpenCV/cameraOFF/CNNOFF/cloudOFF, --dump-detections. Raspberry Pi5+Hailo8/4.23, measured2599 input frames/32.001423seconds, pooled81.215139FPS; GT evaluation covers2595frames. Every new MOT is byte-identical to PR41's frozen3aa4d05 MOT. These are reruns of the original artifact, not scores for a rebuilt HEF.

| Artifact / clip | E2E FPS | IDF1 | MOTA | IDsw | IDs | MOT detection F1 | Returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| run1 existing / easy | 83.645 | .718431 | .559509 | 0 | 2 | .718431 | 0/1 |
| run1 existing / medium | 88.630 | .399173 | .249354 | 0 | 1 | .399173 | 0/1 |
| run1 existing / hard | 77.041 | .251309 | .235793 | 2 | 2 | .383407 | 0/9 |
| run1 existing / pooled | 81.215 | .407619 | .312100 | 2 | 5 | .477037 | 0/11 |
| historical cal500 / pooled, Pi5+Hailo8 | 78.856 | .800330 | .749374 | 9 | 12 | .877338 | 4/11 |
| supplied case2 BoT-SORT / pooled, Linux x86_64/A100 detector | not measured | .509 | .806 | 25 | not measured | .900 | 0/11 |

Cal500 is a historical baseline; x86 reference differs in geometry/runtime/thresholds/tracker, not a controlled tracker comparison. No mAP@50 or blind generalization measurement. Apple M3 Pro host suite:599passed,7skipped; DFC parsing/execution of the newly generated range command remains pending external compile. Existing Ultralytics export AGPL-3.0; no new repo dependency/model/dataset. All exact frame-level inputs/outputs and actual compile log/HAR are external under diagnosis_c; fresh caches READY/manifest, captures, scores, returns and source/HEF hashes under pi/cache_run1_fix and sibling evidence. Pi idle, lock free, left powered on.

## Run1 train-calibration score remap — 2026-11-21

Apple M3 Pro CPU replay; raw detections captured on Raspberry Pi 5 + Hailo-8/HailoRT4.23. **Practice clips are tuned on; scores are not blind.** Tracker source/defaults unchanged from this branch (motion0/camera off/CNN off/cloud off). Historical cal500 is the fixed .800330/4-of-11 reference, not a rerun using another branch's new defaults. Supplied x86 SkyTracker is the original case2 camera-off output on Linux x86_64 with A100 detector cache, not a controlled rectangular-HEF comparison.

Fitted only on all500 original training calibration JPEGs, not the60 practice diagnosis frames or practice GT. Actual Pi HEF/host ONNX inference used identical 576x1024 RGB uint8 preparation (ONNX NCHW /255), NMS .05/.6/max50; one-to-one IoU>=.5 box matching yields555 score pairs. Least-squares monotonic `sigmoid(0.5337354401885797*logit(s)+1.6375361354529359)` has paired training MAE .0417896463. Match-only fitting is not correctness probability calibration; it can bias low-score extrapolation. The fitted .05 score maps to about .5165, admitting nearly all native-NMS survivors through .5. No practice-driven remap choice/search was performed. JSON is bound to run1 HEF SHA256 eb779871650d6dd7a5918d4397057c604c9ff9ab61d9db64ff04c6315ac555c5 and default off.

The .82/.35 multiplier below is **practice-derived diagnostic only, not deployable evidence**, clipped to[0,1]. Detection F1 in this table scores emitted MOT boxes (including tracker confirmation); raw .05 boxes remain unchanged (original raw F1 .896191). Returns use unchanged scripts/case2 defaults: minimum gap15, before30/return60 frame windows, IoU.5; every GT return remains in the denominator. IDs are observed output counts, summed by sequence, never assumed.

| Configuration / clip | IDF1 | MOTA | IDsw | IDs | MOT det F1 | Returns |
|---|---:|---:|---:|---:|---:|---:|
| train-fitted remap / easy | 0.890714 | 0.933742 | 3 | 4 | 0.967783 | 0/1 |
| train-fitted remap / medium | 0.647482 | 0.842377 | 1 | 5 | 0.920863 | 1/1 |
| train-fitted remap / hard | 0.843447 | 0.738285 | 2 | 5 | 0.855085 | 5/9 |
| train-fitted remap / pooled | 0.809999 | 0.805007 | 6 | 14 | 0.896593 | 6/11 |
| historical cal500 / easy | 0.903306 | 0.955828 | 3 | 3 | 0.979414 | 0/1 |
| historical cal500 / medium | 0.797732 | 0.886305 | 1 | 4 | 0.945180 | 1/1 |
| historical cal500 / hard | 0.760902 | 0.612662 | 5 | 5 | 0.810877 | 3/9 |
| historical cal500 / pooled | 0.800330 | 0.749374 | 9 | 12 | 0.877338 | 4/11 |
| practice multiplier DIAGNOSTIC / easy | 0.933420 | 0.874847 | 0 | 2 | 0.933420 | 1/1 |
| practice multiplier DIAGNOSTIC / medium | 0.921254 | 0.854005 | 0 | 2 | 0.921254 | 0/1 |
| practice multiplier DIAGNOSTIC / hard | 0.700571 | 0.717846 | 4 | 2 | 0.839429 | 4/9 |
| practice multiplier DIAGNOSTIC / pooled | 0.804701 | 0.782754 | 4 | 6 | 0.879852 | 5/11 |
| supplied x86 run1 SkyTracker / easy | 0.894504 | 0.933742 | 3 | 3 | 0.967783 | 0/1 |
| supplied x86 run1 SkyTracker / medium | 0.642393 | 0.855297 | 2 | 4 | 0.928479 | 1/1 |
| supplied x86 run1 SkyTracker / hard | 0.719825 | 0.735294 | 3 | 5 | 0.855816 | 4/9 |
| supplied x86 run1 SkyTracker / pooled | 0.743034 | 0.806120 | 8 | 12 | 0.898423 | 5/11 |

Raspberry Pi5 + Hailo8/HailoRT4.23 actual full-clip headless E2E (decode + four-slot inference/remap + unchanged tracker + MOT write, no rendering), one pass per clip with detection-cache capture: easy 82.785 FPS (511 frames/6.172643s), medium 82.386 FPS (713 frames/8.654364s), hard 71.420 FPS (1375 frames/19.252349s); pooled 76.263 FPS (2599 frames/34.079356s). All three live MOT files are byte-identical to remapped host replay. Finish temperatures temp=71.9'C,temp=77.4'C,temp=82.3'C. Pi idle, shared lock free, left powered on. Cached inference timings are not E2E throughput; no render throughput or independent generalization measured.

Host regression: 601 passed,7 skipped on Apple M3 Pro CPU. Calibration unit coverage verifies monotonicity, bounds, score gating, unchanged geometry/class, HEF hash rejection, positive slope and known-curve fitting. No new dependency/model/data added; existing Ultralytics export remains AGPL-3.0. External score_d evidence retains paired predictions, config, transformed caches, scoring/returns JSON, live timings and byte comparison. Original raw cache retained unchanged. This is a no-recompile trial, not independent validation or automatic promotion over cal500.

## Private-repo range01 compile notebook — 2026-11-21

Apple M3 Pro CPU static validation: all8 Python cells parse; first cell uploads and
checks the committed compiler SHA256, original Drive input IDs/checksums retained,
fresh ONNX out-dir/opt0/compression0 verified. Four synthetic log cases: complete500
with forced range accepted; wrong64, incomplete499/500, and missing range rejected.
Full host suite601 passed/7 skipped. Existing run1 notebook unchanged byte for byte.
No DFC compilation or new HEF was executed; range01 accuracy and compile time are
not measured. Reuses existing separately supplied proprietary DFC3.34 bootstrap,
with unchanged licence requirements; no model/data/dependency added.

## 2026-11-21 · Run1 calibrated medium short-fragment recovery
Hardware: Darwin arm64 CPU host, replaying unchanged Raspberry Pi 5 + Hailo-8 run1 calibrated detection caches; camera correction OFF. Tracker-only timing, no new end-to-end FPS measurement. Reused practice data, not blind.

Eight global configurations: baseline; equivalent score-floor translations f=0.10/0.16/0.20/0.24/0.30; global max_speed_boxes_s=48; reentry_motion_bridge=true. No per-video parameter, drone-count prior, training, new dependency, Pi action, or cache edit. Scores at f=.16 improve pooled IDF1 to .815967 but hurt medium/hard; global speed48 raises medium to .911707 but lowers easy/hard to .813367/.744870. Rejected active-speed prototype also hurt easy/hard; final implementation changes only re-entry. No other new option enabled.

| Configuration | Pooled IDF1 | MOTA | ID switches | Returns | Easy IDF1 | Medium IDF1 | Hard IDF1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | .809998512 | .805006954 | 6 | 6/11 | .890713834 | .647482014 | .843446938 |
| Motion bridge | .872191638 | .805285118 | 5 | 6/11 | .890713834 | .920863309 | .843446938 |

Dominant cause: GT1 has 209 matches under ID1 and 306 under ID2. ID2 was originally confirmed on bottom-edge clutter at frame201, then stole the fast drone at frame388. At frame366 the drone's last observed centre is approximately (587,801); frame388 is approximately (1880,886), gap .733s. The original 12 box-lengths/s gate rejects correct lost ID1 before scoring; stale clutter ID2 costs1.392. Raising birth thresholds alone removes clutter but leaves a new-ID split. Baseline medium has 70 FN,51 FP,18 visible fragments,one switch, detection F1 .920863309. Motion bridge restores all515 GT1 matches to ID1, zero switches; FN/FP/fragments and all measured boxes remain unchanged. Global motmetrics IDTP495→704,IDFP260→51,IDFN279→70: exactly209 identity matches recovered, isolating identity recovery rather than detector improvement.

Opt-in config: configs/reentry_motion_bridge.json via eval_idlayer.py --config. For gaps <=history_s (2s default), both fragments need >=3 coherent recent observed centres, speeds above the prior, same velocity hemisphere, and bounded bridge residual. Fits reject >2 noise-sigma residual and cap speed at4x prior. Trapezoidal motion, bounded residual and acceleration uncertainty replace the inappropriate capped-motion residual; a bounded one-unit positive-evidence bonus competes against diffuse stale identities. Size gates, non-overlapping lifetimes, joint assignment and confirmation remain. Active matching/defaults unchanged. Blind/overlapping observations cannot license the bridge.

LOVO chooses maximum pooled training-pair IDF1 subject to no individual training-clip IDF1 regression; ties prefer baseline. Easy held out: bridge, .890713834 (baseline .890713834); medium held out: baseline, .647482014 (baseline .647482014); hard held out: bridge, .843446938 (baseline .843446938). Pooled held-out IDF1 .809998512/MOTA .805006954/6 switches/6-of11 returns. Medium gain is NOT independently demonstrated by LOVO: the other two clips give no signal to enable the option. Keep default OFF and seek new labelled fast-motion sequences.

Four raw extra-video caches remapped into a separate output directory using the existing HEF-bound calibration; inputs untouched. In test1/2/3/4 order, baseline and bridge identical: IDs4/1/2/2; contiguous-output segments24/4/4/40; mean segment lengths22.375/178.750/418.750/83.300 frames; mean observations per ID134.250/715.000/837.500/1666.000. All four six-column MOT files byte-identical (sanity only, no GT accuracy claim).

All three default-OFF outputs byte-identical to frozen remap baseline; ON easy/hard also byte-identical. Seven alternating-order paired replays,2599 source frames each: median OFF .139317301ms/frame, ON .148118777; median paired delta +.008302681ms/frame (tracker.step only, cache I/O/MOT write/detector excluded). Source detector hardware is Pi5/Hailo8; timing measured only on host. Full suite tail: 613 passed,7 skipped,5 warnings in11.75s. Diagnostic reports include temporal events, global motmetrics IDF1 assignment/IDTP/IDFP/IDFN, per-frame FN/FP/switches/fragments and per-GT-ID coverage intervals. Evidence: external verified_grid/{grid,lovo,extra_sanity}.json, medium_diag/, medium_best_diag/, best_scored/, best_returns/, timing.json and pytest-final.txt; summary .agent/report.md. Git pull/staging/local commit blocked by shared metadata sandbox permissions; no push/PR attempted.


## 2026-11-21 — Motion bridge actual Pi follow-up
Raspberry Pi 5 + Hailo-8, run1 576×1024 HEF, train-only score calibration, OpenCV, async inflight4, headless camera/CNN/cloud off. Three full practice clips per mode under shared flock. ON/OFF pooled IDF1 .872192/.809999, MOTA .805285/.805007, switches5/6, returns6/11 each; medium IDF1 .920863/.647482, easy/hard unchanged. ON/OFF end-to-end FPS easy82.814/83.047, medium83.532/83.318, hard72.045/73.920; pooled76.913/78.020 (2599 frames/mode divided by summed seconds). ON/OFF p50/p95 latency ms easy48.039/49.055 vs47.881/48.823; medium47.702/49.282 vs47.787/49.315; hard49.026/86.085 vs48.658/79.528 (includes async queues). ON matches Mac bridge replay3/3; OFF matches calibrated Mac baseline3/3 but differs3/3 from requested uncalibrated capture_run1_fix. Host Apple M3 Pro CPU:616 tests passed,7 skipped,5 warnings. Single paired observation per clip; reused data, no independent accuracy evidence; keep default OFF. Full concise report: .agent/report2.md. External evidence: _p90/pi_bridge/.

## Easy measured active-speed evidence — 2026-11-21
Darwin arm64 CPU; calibrated run-1 Pi5/Hailo8 cached detections, motion bridge ON, camera correction OFF. Baseline→candidate: pooled IDF1 .872192→.882213, MOTA .805285→.806676, switches5→3, returns6/11→6/11; easy .890714→.933165, medium .920863 unchanged, hard .843447 unchanged. Medium/hard MOTs byte-identical; default all-OFF reproduces all3 frozen calibrated MOTs. Four extra calibrated videos byte-identical: IDs4/1/2/2, contiguous tracks24/4/4/40, mean track length22.375/178.75/418.75/83.3 frames. Raw→calibrated extra arrays verified exactly. Seven alternating paired replays (2599 frames each) median tracker cost .147908→.160039ms/frame, added .012130ms; excludes detector/I/O, Pi E2E unmeasured. LOVO held easy/medium/hard .890714/.920863/.843447 (selected OFF/ON/ON), pooled .872192; no independent generalization claim. Two selectable configs; four development settings total. Full suite625 passed/7 skipped,9 focused new tests. Details: EASY_IDENTITY.md; local evidence .agent/easy/.
## 2026-11-21 — Hard output-support diagnosis (Tahaa00)
Apple M3 Pro / Darwin arm64 CPU; cached calibrated Waleed run-1 Pi5/Hailo8 detections, camera correction off, motion bridge on. Reused practice clips, not blind validation. No new dependency, model, dataset, training or Pi run.

Hard `diagnose_frames.py` result: IDTP1522, IDFP81, IDFN484 = 463 unmatched GT boxes +21 matched under the wrong global identity. GT1 has85 misses/14 fragments/no switches; GT2 has378 misses/16 fragments/2 switches. GT2 uses ID2 for526 matches and ID4 for21 (frame1034 and1086–1105). ID4 also has20 unmatched boxes. IDs3/5 are entirely unmatched,9/21 boxes; the remaining10 FP boxes belong to IDs1/2. Already-confirmed output therefore still carries short clutter tracks. Of463 FN, only40 have a raw cached detection at IoU≥.5 (GT1:21/85; GT2:19/378);423 lack raw support at that threshold. Below-floor detections and localization errors cannot be distinguished here.

Twelve unique candidates total: baseline, five unconditional coasting durations (1/30,2/30,.1,.15,.2s), five closed-gap endpoint durations (2/30,.1,.2,.35,.5s), and one measured-support threshold (.75s). No per-clip settings or drone-count assumption. Coasting1/30 loses medium IDF1 .920863→.914103; longer coasting also fails. Closed-gap2/30 recovers11 hard matches with2 added FP (pooledIDF1 .876092), but support confirmation is more valuable and is the only retained new behavior. Closed-gap.2 has pooledIDF1 .876572 but regresses medium MOTA .843669→.842377.

Config: `configs/reentry_output_support.json` = `{"reentry_motion_bridge":true,"output_min_support_s":0.75}`. Counts emitted measured samples/fps per ID (23 samples at30fps), not elapsed lifetime; no estimates count. Original measurements are released at promotion, unpromoted buffers expire with the identity, promoted buffers are freed. Association/cardinality/re-entry remain unchanged. Predictions stay exactly six-column MOT and sorted by frame/ID.

| Replay | pooled IDF1 | MOTA | switches | returns | easy IDF1 | medium IDF1 | hard IDF1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Motion bridge baseline | .872192 | .805285 | 5 | 6/11 | .890714 | .920863 | .843447 |
| Output support .75s | .880974 | .823922 | 5 | 6/11 | .890714 | .943700 | .850517 |

All67 removed rows are unmatched FP: hard30 and medium37; no GT match removed, easy MOT byte-identical. Pooled FN582 unchanged, FP113→46. Hard FN463 unchanged, FP60→30, switches2 and returns5/9 unchanged, MOTA .738285→.753240.

LOVO selects by pooled training IDF1 subject to no training-clip IDF1/MOTA regression, including all12 candidates; ties prefer baseline/earlier candidates. Hold easy: support.75, IDF1 .890714; hold medium: closed-gap.2, IDF1 .921995/MOTA .842377; hold hard: support.75, IDF1 .850517. Pooled LOVO IDF1 .876598/MOTA .813352,5 switches. The held-medium MOTA regression shows selection risk, despite the fixed final config preserving or improving every practice clip. Historical rejected candidate metrics and MOTs are retained under `.agent/hard_study/`; `eval_hard_output.py --diagnostic-grid GRID_JSON` includes them in selection without replaying removed behaviors. Without these arguments it reruns baseline/support only.

Four unlabelled RAW extra caches were remapped into a separate output directory using the frozen run1 calibration and HEF provenance check; originals untouched. Values are emitted IDs / contiguous output track segments / mean segment length in frames, baseline→support: test1 `4/24/22.375→4/24/22.375`; test2 `1/4/178.75→1/4/178.75`; test3 `2/4/418.75→1/2/834.0`; test4 `2/40/83.3→2/40/83.3`. Test3 loses one7-box ID; without GT it may be a brief real sighting. Internal created IDs do not change; emitted counts do not grow.

Five warmed alternating paired replays: median paired added tracker.step cost +.000039ms/frame (range −.000584 to+.005108), effectively timing noise; baseline/support median .146227/.146030ms. Detector, decoding, stabilization, writing and output buffering delay excluded; no Pi/end-to-end speed claim. Default-zero exact-byte parity14/14 versus original HEAD across7 caches with motion bridge off/on. Full suite625 passed,7 skipped,5 warnings in11.36s; nine new focused tests pass. Exact config replay matches scored candidate3/3.

Open limits: initial support delay (sparse sightings wait longer), short true appearances may be suppressed, wrong-ID returns and detector misses persist, no live pipeline CLI wiring or Pi validation, no independent labelled generalization claim.

## 2026-11-21 — Combined velocity evidence and output support (Taha)
Apple M3 Pro / Darwin arm64 CPU replay of calibrated Pi5/Hailo8 run1 caches, camera correction off; reused practice, no training or hardware run. Both options remain disabled by default. `configs/p90_combo.json` enables motion bridge, measured active velocity evidence and .75s measured output support. CLI now exposes both options; support-enabled pipeline MOT rows are buffered and sorted by frame/ID like the evaluator.

Bridge → combo, IDF1 / MOTA / switches / same-ID returns: easy .890714/.933742/3/0-of-1 → .933165/.939877/1/0-of-1; medium .920863/.843669/0/1-of-1 → .943700/.891473/0/1-of-1; hard .843447/.738285/2/5-of-9 → .850517/.753240/2/5-of-9; pooled .872192/.805285/5/6-of-11 → .891092/.825313/3/6-of-11. Baseline evaluator and Case2 scorer both completed; historical capture is only the Case2 reference, not the calibrated bridge baseline.

Four-choice LOVO maximizes pooled training IDF1 with no per-training-clip IDF1/MOTA regression; equal scores prefer fewer features. Held easy selects support (training .877933, held .890714); held medium selects combo (training .875895, held .943700); held hard selects combo (training .938272, held .850517). Pooled held-out IDF1 .880974 / MOTA .823922 /5 switches. These clips were reused in feature development, so this is not independent validation.

Existing score-remapped extras, emitted IDs/contiguous track segments bridge→combo: test1 4/24→4/24; test2 1/4→1/4; test3 2/4→1/2; test4 2/40→2/40. Seven test3 rows disappear; no GT establishes whether they are clutter or a brief true sighting. Support delays initial output and can suppress short sightings; the pipeline stores enabled output rows until EOF to preserve MOT ordering. No new Pi or end-to-end timing measured.

Full suite:644 passed,7 skipped,5 warnings in10.94s;50 focused pipeline/feature tests passed. Default/bridge output bytes match both merge parents on all seven practice/extra caches (28/28 comparisons). No conflict markers remain. Detailed handoff: `.agent/report.md`; external combo evidence contains configurations, predictions, scores, returns, LOVO selection, sanity counts, parity and pytest log. No Git metadata writes, push, PR or deployment.

### 2026-11-21 — paired combo on actual Pi

Raspberry Pi 5 Model B Rev 1.1 + Hailo-8, calibrated run1 576x1024 HEF, OpenCV/async4, camera/CNN/cloud off; Apple M3 Pro CPU scoring. Six shared-flock runs, one pair per practice clip. BRIDGE → COMBO pooled IDF1 .872192 → .891092, MOTA .805285 → .825313, switches 5 → 3, same-ID returns 6/11 → 6/11; end-to-end FPS 77.186 → 77.606 (2599 frames / summed elapsed per setting). mAP@50 not measured. All six requested MOT comparisons byte-identical; 76 staged files SHA256-identical. Per-clip scores, FPS and latency p50/p95: [.agent/report2.md](../.agent/report2.md); evidence in external pi_combo directory. Frame latency excludes measured-support waiting and COMBO final sorted MOT flush at EOF; raw samples unavailable for pooled quantiles. Reused practice, single timing pair; no independent generalization or speedup claim. Pi left on, no pipeline process, lock free.
## Range01 HEF validation and new-flight capture — 2026-11-21

Raspberry Pi 5 + Hailo-8 / HailoRT4.23; run-D interpreter `primesol_moez/venv/bin/python`, same branch runtime and four-slot headless deployed defaults: camera/CNN/cloud off, no tracker overrides. Every Pi run used the shared flock; no installs, reboot or power-cycle. Apple M3 Pro CPU scoring. Practice clips are tuned on, not blind. Range01 SHA256 `c7f88a023c1ffdcb2a81421343c28274b398d276f2ce6e00d5c809d80bbdab70`; score calibration absent for this HEF.

Same diagnosis-C RGB inputs, 20 evenly sampled frames per clip (60 total), Hungarian one-to-one IoU>=.5 matching: 75 pairs, median HEF/ONNX scores .349020/.819878, median IoU .938339, score MAE .463954. Scores remain depressed; range-only recompilation did not recover confidence. This does not identify the remaining internal quantization cause.

| Configuration / clip | E2E FPS | IDF1 | MOTA | IDsw | IDs | MOT det F1 | Returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| range01 raw / easy | 83.673 | 0.718431 | 0.559509 | 0 | 2 | 0.718431 | 0/1 |
| range01 raw / medium | 86.648 | 0.399173 | 0.249354 | 0 | 1 | 0.399173 | 0/1 |
| range01 raw / hard | 75.775 | 0.252013 | 0.235294 | 2 | 2 | 0.383253 | 0/9 |
| range01 raw / pooled | 80.015 | 0.407956 | 0.311822 | 2 | 5 | 0.476936 | 0/11 |
| run1 + train calibration / easy | 82.785 | 0.890714 | 0.933742 | 3 | 4 | 0.967783 | 0/1 |
| run1 + train calibration / medium | 82.386 | 0.647482 | 0.842377 | 1 | 5 | 0.920863 | 1/1 |
| run1 + train calibration / hard | 71.420 | 0.843447 | 0.738285 | 2 | 5 | 0.855085 | 5/9 |
| run1 + train calibration / pooled | 76.263 | 0.809999 | 0.805007 | 6 | 14 | 0.896593 | 6/11 |
| historical cal500 / easy | 82.299 | 0.903306 | 0.955828 | 3 | 3 | 0.979414 | 0/1 |
| historical cal500 / medium | 83.275 | 0.797732 | 0.886305 | 1 | 4 | 0.945180 | 1/1 |
| historical cal500 / hard | 75.601 | 0.760902 | 0.612662 | 5 | 5 | 0.810877 | 3/9 |
| historical cal500 / pooled | 78.856 | 0.800330 | 0.749374 | 9 | 12 | 0.877338 | 4/11 |

Pooled throughput is total decoded frames / sum of live pipeline seconds; range01 decoded2599 frames, GT scoring covers2595. F1 scores emitted MOT boxes, not raw detector AP. Case2 defaults: gap15, before30, return60, IoU.5; all11 returns retained. Comparator scores/timings are prior measured Pi runs, not new reruns. IDs are observed and summed per clip, never assumed.

Selected old run1 plus train-only SHA-bound calibration by highest pooled IDF1 (.809999 vs .407956); tie-break unnecessary. New flight has no GT and was not tuned on. Raw six-column Pi output and detection dump remain external in newvid; checksum, FPS/frame/ID/row counts are in report_e.md. No HEF, video or new-flight output committed. Host regression on Apple M3 Pro CPU:601 passed,7 skipped. No source/default changes or new dependencies; existing model export remains AGPL-3.0. External evidence: sanity_e_summary.json, pi/range01_e/manifest.json, pi/cache_run1_range01, pi/scored_range01 and pi/case2_range01.

## Headless pipeline and output-support sweep — 2026-11-21 (Almoez, `task/remove-demo`)

Raspberry Pi 5 + Hailo-8, HailoRT 4.23, Python 3.13.5, OpenCV 4.10.0, NumPy 2.2.4; OpenCV 4 threads / OpenBLAS 1; shared flock, SoC ≤60 °C before each run. Run1 576×1024 HEF `eb779871…` + `configs/run1_score_calibration.json`, OpenCV decoder, async inflight 4, camera/CNN/cloud off, `--motion-bridge on --active-velocity-evidence on --output-min-support-s 0.75`, headless. Medium practice clip (`b1d30045…`, 713 frames). Scored on Apple M4 CPU against `gt.txt` (IoU 0.5).

| Pi run | E2E FPS | p50/p95 ms | IDF1 | MOTA | IDsw | IDs | Det F1 | FP | misses | same-ID returns | MOT SHA256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| main `b7f1b73` | 82.812 | 48.08/49.69 | 0.9437 | 0.8915 | 0 | 2 | 0.9437 | 14 | 70 | 1/1 | `71e8f131…` |
| `task/remove-demo` (no `--demo`) | 82.500 | 48.34/49.90 | identical | | | | | | | | `71e8f131…` |

The branch MOT is byte-identical to main, and the main MOT is byte-identical to the Mac replay of the calibrated run1 cache with the same flags. Temperatures 49.4→62.6 °C and 51.0→64.2 °C; current-throttle bits stayed clear (0xe0000 = historical flags). `--demo` now exits with an argparse error. `render_mot_video.py` on the Pi drew all 718 rows into a 713-frame 1920×1080 H.264 file (rendering is offline, after the timed run; not part of FPS). One timing observation per build; the 0.38 % FPS difference is not a claimed speed change.

Output-support sweep, Apple M4 CPU replay of the calibrated run1 Pi caches (three practice clips, bridge + velocity evidence on, only `output_min_support_s` varied; 0.75 reproduces the recorded combo pooled IDF1 .891092):

| support s | frames | IDF1 | MOTA | IDsw | IDs out | Det F1 | FP | misses | returns | easy/medium/hard IDF1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 – 0.3 | 0–9 | 0.8822 | 0.8067 | 3 | 13 | 0.8971 | 113 | 579 | 6/11 | 0.933/0.921/0.843 |
| 0.4 | 12 | 0.8846 | 0.8117 | 3 | 11 | 0.8995 | 95 | 579 | 6/11 | 0.933/0.926/0.846 |
| 0.5 | 15 | 0.8863 | 0.8153 | 3 | 10 | 0.9012 | 82 | 579 | 6/11 | 0.933/0.934/0.846 |
| 0.6 | 18 | 0.8883 | 0.8195 | 3 | 9 | 0.9033 | 67 | 579 | 6/11 | 0.933/0.944/0.846 |
| **0.75** | 23 | **0.8911** | **0.8253** | 3 | 8 | **0.9061** | 46 | 579 | 6/11 | 0.933/0.944/0.851 |
| 1.0 | 30 | 0.8950 | 0.8175 | 2 | 7 | 0.9013 | 46 | 608 | 6/11 | 0.951/0.944/0.851 |
| 1.5 | 45 | 0.9006 | 0.8178 | 0 | 6 | 0.9006 | 26 | 629 | 6/11 | 0.951/0.944/0.860 |

Below 0.75 s only false boxes return (misses constant at 579); above it real drone boxes are dropped (misses +29 / +50) while IDF1 and switches improve. 0.75 s has the best MOTA and detection F1. These clips were used to design the feature, so the 1.0/1.5 gains are not independent evidence; keep 0.75. Output support preserves original frame numbers in the scored file but delays availability until later support or EOF; this is lookahead, not strict realtime.

## 2026-11-21 · Same-edge clipped-box replay

Apple M3 Pro, arm64 CPU, saved calibrated run-1 Pi detections on 2,599 frames. Compared the frozen p90 combo with configs/reentry_clipped_border.json using the same 0.75 s confirmation. Pooled IDF1 0.891092 → 0.899805, MOTA 0.825313 → 0.825591, switches 3 → 2, same-ID returns 6/11 → 7/11. Misses 579, extras 46, track fragmentations 60 and mixed predicted IDs 0 in each. Only 29 ID entries changed. Replaying historical cal500 detections and four additional unlabeled clips gave identical per-clip prediction files between tracker versions. Practice clips informed the experiment. Independent labeled validation and end-to-end Pi FPS are pending.

## 2026-11-22 — Strict causal output (offline practice replay)

Apple M3 Pro CPU, macOS arm64, saved Raspberry Pi 5 + Hailo-8 run1 detections, 2,599 reused-practice frames at 30 FPS. Frozen HEF-bound train calibration applied once in memory. Delayed .75-second combo reproduces IDF1 **.891092** / MOTA **.825313** / IDSW **3**, FP46/FN579. Chosen [realtime config](../configs/realtime.json): no additional support gate, both motion controls on, existing tentative ID confirmation retained.

| Clip | IDF1 | MOTA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|
| easy | 0.933165 | 0.939877 | 1 | 2 | 46 |
| medium | 0.920863 | 0.843669 | 0 | 51 | 70 |
| hard | 0.843447 | 0.738285 | 2 | 60 | 463 |
| pooled | 0.882213 | 0.806676 | 3 | 113 | 579 |

Sixty configurations measured: N=0,1,2,3,4,5,6,8,10; seconds=.1,.25,.5,.75,1; each with motion bridge/velocity evidence on/off; four immediate-ID diagnostics rejected. Gate-only LOVO with the deployed motion controls fixed on: **.880394** (gate10 when easy held out; gate0 otherwise). Full-control LOVO: **.808975** (easy n10/b1v0; medium n0/b0v1; hard n0/b1v1). The final all-practice fit .882213 is optimistic; no blind generalization claim.

Same Apple M3 Pro CPU, production tracker + ID + format + output flush, three fresh passes, 7,797 frame samples: pooled p50/p95/max **0.158375/0.229467/0.543667 ms**. Excludes decode/inference/cache load/stabilization/fsync; end-to-end FPS and mAP@50 **not measured**. Thirty real-cache prefix checks and six parent default/combo byte checks pass. Full host suite **750 passed / 7 optional skips**, with `OPENCV_VIDEOIO_PRIORITY_AVFOUNDATION=0` to avoid unavailable sandbox hardware encoding.

Per-clip/full sweep, audit, LOVO and CPU details: [realtime report](../.agent/realtime_report.md); reproducible [runner](../scripts/eval_realtime.py), [latency checker](../scripts/latency_report.py), [Pi measurement script](../scripts/pi/measure_realtime.sh). Pi offline; script syntax checked only, no deployment or live latency measurement. Main already includes PR49 single-file output; redeploy the runtime source bundle and new config/scripts to the actual release before using realtime. No new dependency/model, training, source-data writes, commit or push.

## 2026-11-22 — Causal CNN trust gate (`--cnn-trust-gate 0.96`)

Darwin arm64 CPU, calibrated Pi 5 + Hailo-8 run-1 caches (`cal_caches`, 2,599 frames across easy/medium/hard), `colab/f3/model.onnx` (`onnxruntime CPU`, `cv2.setNumThreads(1)`), `align="global"`, `prev_shift=None`. Reused practice clips; Pi end-to-end FPS and mAP@50 not measured.

| Mode | Easy IDF1 | Medium IDF1 | Hard IDF1 | Pooled IDF1 | MOTA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Realtime, no gate ([realtime.json](../configs/realtime.json)) | 0.933165 | 0.920863 | 0.843447 | 0.882213 | 0.806676 | 3 | 113 | 579 |
| Delayed 0.75 s hold ([p90_combo.json](../configs/p90_combo.json)) | 0.933165 | 0.943700 | 0.850517 | 0.891092 | 0.825313 | 3 | 46 | 579 |
| **Realtime + CNN trust gate (`0.96`, [realtime_cnn.json](../configs/realtime_cnn.json))** | 0.933165 | 0.943700 | 0.860373 | **0.896614** | **0.825591** | **1** | **26** | 600 |

- Per-clip `cnn_trust_gate=0.96` (MOTA / IDSW / FP / FN): easy `0.939877 / 1 / 2 / 46`, medium `0.891473 / 0 / 14 / 70`, hard `0.753739 / 0 / 10 / 484`.
- CNN gate work over 2,599 frames: **114** calls (**115** patches, **108** suppressed observations); `eval_realtime.py` pooled CPU post-decode+tracker+gate+write latency mean/p50/p95 **0.649 / 0.528 / 1.569 ms** (vs `0.164 / 0.158 / 0.228 ms` without gate); `run_pipeline.py` CNN stage mean **0.197 / 0.269 / 0.302 ms** on easy/medium/hard; all 30 real-cache prefix checks and 3/3 `run_pipeline.py` MOT parity checks pass.
- Prior offline LOVO (`eval_cnn_gate.py`, `_realtime_agy/fp_cnn/report.md`): **0.896208**.


### Pi 5 + Hailo-8 hardware run — 2026-11-22 (release ab33e6ff)

Raspberry Pi 5 + Hailo-8, HailoRT 4.23, OpenCV 4.10 DNN CPU for the CNN, run-1 HEF + `run1_score_calibration.json`, OpenCV decoder, `--realtime on --motion-bridge on --active-velocity-evidence on --cnn-trust-gate 0.96`, all three practice clips (2,599 frames). Latency is `time_answer - time_got_frame` from `detection.txt`; FPS from `time_got_frame`. Scored on Apple Silicon against `gt.txt` (IoU 0.5).

| Hailo queue | FPS | Latency p50 / p95 / max (ms) | Pooled IDF1 | MOTA | IDSW | FP | FN |
|---|---:|---|---:|---:|---:|---:|---:|
| `--hailo-inflight 1` | 30.2 | 26.3 / 27.6 / 37.4 | 0.896614 | 0.825591 | 1 | 26 | 600 |
| **`--hailo-inflight 2` (realtime default)** | **59.2** | **26.3 / 31.2 / 89.6** | 0.896614 | 0.825591 | 1 | 26 | 600 |
| `--hailo-inflight 3` | 65.6 | 36.1 / 52.4 / 120.4 | 0.896614 | — | — | — | — |
| `--hailo-sync` | 30.4 | 26.1 / 27.2 / 32.4 | 0.896614 | 0.825591 | 1 | 26 | 600 |
| `--hailo-inflight 4` | 64.9 | 50.5 / 77.6 / 129.1 | 0.896614 | 0.825591 | 1 | 26 | 600 |

Boxes and IDs are identical across queue modes and to the offline replay. Previous deployed release 81419d88 (0.75 s hold, inflight 4): p50 42 ms but p95 234 ms and max 8,826 ms from held output. Each output folder held exactly one 8-column `detection.txt`. The SoC reached 82–83 °C and set the soft temperature-limit flag during back-to-back runs (likely cause of the 90 ms hard-clip maximum). Inflight-3 MOTA/IDSW/FP/FN were not scored separately.

### Sliding-window `TrustGate` sweep — 2026-11-22

Darwin arm64 CPU (`onnxruntime CPU`, `cv2.setNumThreads(1)`), calibrated run-1 caches (`cal_caches`, 2,599 frames across easy/medium/hard), `colab/f3/model.onnx`, `align="global"`. Reused practice clips; Pi end-to-end FPS, mAP@50, and pytest not run here.

| Window | Threshold | Easy IDF1 / FP / FN | Medium IDF1 / FP / FN | Hard IDF1 / FP / FN | Pooled IDF1 | MOTA | IDSW | FP | FN | CNN calls |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| None | 0.94 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8596 / 13 / 484 | 0.896208 | 0.824757 | 1 | 29 | 600 | 113 |
| None | 0.95 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8604 / 10 / 484 | 0.896614 | 0.825591 | 1 | 26 | 600 | 114 |
| **None** | **0.96** | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8604 / 10 / 484 | **0.896614** | **0.825591** | **1** | **26** | 600 | 114 |
| None | 0.97 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8604 / 10 / 484 | 0.896614 | 0.825591 | 1 | 26 | 600 | 114 |
| 3 | 0.94 | 0.9332 / 2 / 46 | 0.9418 / 17 / 70 | 0.8498 / 37 / 467 | 0.890290 | 0.821419 | 3 | 56 | 583 | 71 |
| 3 | 0.95 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8500 / 37 / 468 | 0.890824 | 0.821975 | 3 | 53 | 584 | 74 |
| 3 | 0.96 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8500 / 37 / 468 | 0.890824 | 0.821975 | 3 | 53 | 584 | 74 |
| 3 | 0.97 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8500 / 37 / 468 | 0.890824 | 0.821975 | 3 | 53 | 584 | 74 |
| 5 | 0.94 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8505 / 36 / 469 | 0.891092 | 0.821975 | 3 | 52 | 585 | 76 |
| 5 | 0.95 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8505 / 36 / 469 | 0.891092 | 0.821975 | 3 | 52 | 585 | 76 |
| **5** | **0.96** | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8508 / 35 / 469 | 0.891226 | 0.822253 | 3 | 51 | 585 | 77 |
| 5 | 0.97 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8510 / 35 / 470 | 0.891360 | 0.821975 | 3 | 51 | 586 | 78 |
| 8 | 0.94 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8515 / 34 / 471 | 0.891628 | 0.821975 | 3 | 50 | 587 | 80 |
| 8 | 0.95 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8517 / 34 / 472 | 0.891762 | 0.821697 | 3 | 50 | 588 | 81 |
| 8 | 0.96 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8519 / 33 / 472 | 0.891896 | 0.821975 | 3 | 49 | 588 | 82 |
| 8 | 0.97 | 0.9332 / 2 / 46 | 0.9437 / 14 / 70 | 0.8524 / 32 / 473 | 0.892164 | 0.821975 | 3 | 48 | 589 | 84 |

- LOVO (`window` + `threshold` selected by pooled training IDF1 on 2 clips, smallest tie-break): held `easy` picks `(None, 0.95)` (`IDF1 0.933165`); held `medium` picks `(None, 0.95)` (`IDF1 0.943700`); held `hard` ties across 15 configs at training IDF1 `0.938272` and picks `(None, 0.94)` (`IDF1 0.859644`). LOVO pooled: **IDF1 0.896208**, **MOTA 0.824757**, **1 IDSW**, **29 FP**, **600 FN**.
- Finite windows recover the hybrid clutter-then-drone `hard` ID 4 track (FN `600 -> 583–589`, FP `26 -> 48–56`, IDSW `1 -> 3`). On `eval_realtime.py` (`--cnn-trust-window 5 --cnn-trust-gate 0.96`), all 30/30 prefix causality checks pass and pooled CPU latency is `0.638 / 0.521 / 1.519 ms` mean/p50/p95 (`77` CNN calls, `68` suppressed).
