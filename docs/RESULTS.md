# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-21 | Cloud integration A: SkyTracker defaults, no cloud, 3 practice caches / 2,599 frames | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.720636 | 0.781085 | 4 | 9 IDs; reuses correct/total 7/19 (7 GT unknown); tracker mean/p95 0.164/0.238 ms/frame. |
| 2026-11-21 | Cloud integration B: same + global lambda 1, no PD maps | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.633149 | 0.779416 | 10 | 20 IDs; reuses 4/8 (4 unknown); tracker+cloud mean/p95 0.433/0.895 ms/frame. Worse than A. |
| 2026-11-21 | Cloud integration C: same + global lambda 1, aligned texture PD maps | Darwin 25.6.0 arm64 CPU, Python 3.13.15 | not measured | not measured | 0.633149 | 0.779416 | 10 | 18 IDs; reuses 4/10 (6 unknown); tracker+cloud mean/p95 0.429/0.788 ms/frame. Worse than A; conditional lambda search not run. |
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |
| 2026-11-21 | v8s_mac best.pt + ByteTrack (configs/bytetrack_drone.yaml), imgsz 832, conf 0.1, 3 practice videos overall | MacBook, Apple MPS | 67.5 | not measured | 0.373 | 0.658 | 51 | `scripts/baseline_eval.py`; 72 pred IDs vs 6 GT IDs; P 0.907 R 0.749 |
| 2026-11-21 | same + BoT-SORT (configs/botsort_drone.yaml), imgsz 832 | MacBook, Apple MPS | 48.0 | not measured | 0.487 | 0.724 | 36 | 63 pred IDs vs 6; P 0.879 R 0.851 |
| 2026-11-21 | same + ByteTrack, imgsz 1024 | MacBook, Apple MPS | 52.8 | not measured | 0.363 | 0.668 | 51 | 81 pred IDs vs 6; no gain over 832 |
| 2026-11-21 | Possibility cloud defect regressions; 10 clouds × 256 ghosts, 10 candidates/detections, mean over 200 calls | Local macOS arm64 CPU (model unavailable in sandbox), Python 3.13 | not measured | not measured | not measured | not measured | not measured | 93 tests passed; step 1.303 ms, posterior 0.177 ms, combined 1.480 ms; texture map 0.097 ms. Active-observation mass/spread agreement tested at 9.4, 18.25, 30 FPS over 24 seeds. Synthetic only; Pi runtime and real tracking quality unmeasured. |

Cloud integration details (same Darwin arm64 CPU): cached detections and camera transforms, unchanged tracker/cloud defaults, existing MOT scorer at IoU 0.5; no training or per-video tuning. Timing includes PD conversion/setter and excludes diagnostic inspection, GT matching, detector, stabilization, I/O and drawing. Baseline MOT is byte-identical to `eval_idlayer.py` on all three videos. Extra no-GT A→C: IDs 8→13, re-entries 12→7; per-video IDs 3/1/1/3→4/1/1/7 and re-entries 7/0/0/5→6/0/0/1. Counts do not measure correctness. Above 0.95 top cloud probability, fraction correct is B 2/11 and C 2/10 evaluable confirmations with lost IDs (includes new-ID choices; unknown GT excluded). Full table, decision CSV links, cost evidence and calibration: `.agent/cloud_results.md`. Hard C demo: external `demo_hard.mp4`, 1,375 frames, 1280×720 at source 30 FPS; renderer remains offline. Synthetic wrapper tests and full suite: **202 passed**, one existing pandas deprecation warning. End-to-end FPS, mAP@50 and Pi performance not measured. Keep no-cloud for the live demo.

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
