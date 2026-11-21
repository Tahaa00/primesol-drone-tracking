# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |
| 2026-11-21 | v8s_mac best.pt + ByteTrack (configs/bytetrack_drone.yaml), imgsz 832, conf 0.1, 3 practice videos overall | MacBook, Apple MPS | 67.5 | not measured | 0.373 | 0.658 | 51 | `scripts/baseline_eval.py`; 72 pred IDs vs 6 GT IDs; P 0.907 R 0.749 |
| 2026-11-21 | same + BoT-SORT (configs/botsort_drone.yaml), imgsz 832 | MacBook, Apple MPS | 48.0 | not measured | 0.487 | 0.724 | 36 | 63 pred IDs vs 6; P 0.879 R 0.851 |
| 2026-11-21 | same + ByteTrack, imgsz 1024 | MacBook, Apple MPS | 52.8 | not measured | 0.363 | 0.668 | 51 | 81 pred IDs vs 6; no gain over 832 |
| 2026-11-21 | ID layer on **gt boxes** (perfect detections), camera correction **on**, `backfill=True`, default `TrackerConfig` | Raspberry Pi 5 CPU (Hailo not used) | not measured (ID layer alone 100.7–113.5 fps on one core) | n/a (gt boxes) | 0.768 | 0.992 | 12 | `scripts/bench_idlayer_gt.py --camera-correction on --backfill`; CameraMotion 8.0–9.2 ms/frame mean (p95 14.5–16.5), tracker 0.70–0.79 ms; 10 pred IDs vs 6 |
| 2026-11-21 | same, camera correction **off** (identity transform; now the default) | Raspberry Pi 5 CPU (Hailo not used) | not measured (ID layer alone >1000 fps on one core) | n/a (gt boxes) | 0.872 | 0.996 | 7 | tracker 0.78–0.91 ms/frame; medium 0.999 / 0 IDSW vs 0.725 / 5 with correction; 10 pred IDs vs 6 |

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
