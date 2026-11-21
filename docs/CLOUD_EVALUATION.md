# Possibility cloud integration: measured ablation

Camera mode: all frozen A/B/C results below use the cached CameraMotion transforms (**camera correction on**). The ID-layer evaluator now defaults off; reproduce its corresponding baseline with `--camera-correction on`. `eval_cloud.py` continues using cached transforms. New off-default pipeline results are a separate comparison.

2026-11-21. Hardware: Darwin 25.6.0 arm64 CPU; Python 3.13.15. CPU model unavailable in sandbox.

**The possibility cloud makes re-entry recovery worse on these caches. Keep the no-cloud tracker for the live demo.** Pooled IDF1 falls from 0.720636 to 0.633149, ID switches increase from 4 to 10, and IDs increase from 9 to 20 (no map) or 18 (texture map). Neither B nor C improves any practice video IDF1. The conditional {0.5, 2.0} lambda search was therefore not run; there is no D winner.

Only global lambda=1 was evaluated; all TrackerConfig and CloudConfig defaults, seeds and cached inputs were held fixed. Practice data are evaluation-only; no detector/tracker/cloud settings were fitted here. Three previously used videos are not independent evidence of generalization. No new dependency, model or dataset was added.

A = SkyTracker, no cloud; B = cloud lambda 1.0, no PD map; C = cloud lambda 1.0, texture PD map. Score with the existing evaluator at IoU 0.5. OVERALL is pooled MOT scoring, summed IDs/re-entries, and frame-weighted latency (not an average of percentiles).

| Video | Variant | IDF1 | MOTA | IDSW | predIDs | Re-entries correct/total | GT unknown re-entries | tracker+cloud mean ms/frame | p95 ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Easy | A | 0.976832 | 0.954601 | 0 | 2 | 2/2 | 0 | 0.156 | 0.200 |
| Medium | A | 0.961812 | 0.923773 | 0 | 3 | 2/2 | 0 | 0.148 | 0.215 |
| Hard | A | 0.520133 | 0.655533 | 4 | 4 | 3/15 | 7 | 0.175 | 0.247 |
| OVERALL | A | 0.720636 | 0.781085 | 4 | 9 | 7/19 | 7 | 0.164 | 0.238 |
| Easy | B | 0.946775 | 0.953374 | 1 | 3 | 1/1 | 0 | 0.227 | 0.353 |
| Medium | B | 0.651133 | 0.921189 | 2 | 5 | 0/0 | 0 | 0.318 | 0.557 |
| Hard | B | 0.497563 | 0.654038 | 7 | 12 | 3/7 | 4 | 0.569 | 0.983 |
| OVERALL | B | 0.633149 | 0.779416 | 10 | 20 | 4/8 | 4 | 0.433 | 0.895 |
| Easy | C | 0.946775 | 0.953374 | 1 | 3 | 1/1 | 0 | 0.224 | 0.371 |
| Medium | C | 0.651133 | 0.921189 | 2 | 5 | 0/0 | 0 | 0.328 | 0.554 |
| Hard | C | 0.497563 | 0.654038 | 7 | 10 | 3/9 | 6 | 0.559 | 0.869 |
| OVERALL | C | 0.633149 | 0.779416 | 10 | 18 | 4/10 | 6 | 0.429 | 0.788 |

Timing: all 2,599 practice frames, serial A/B/C replays after tests and PD generation finished. Includes tracker lifecycle, cloud costs and PD uint8-to-float conversion/setter. Instrumentation time around confirmation is subtracted; GT matching, CSV/MOT writing, decoding, detection, stabilization and rendering are excluded. Single-run wall-clock timings have host-load noise. End-to-end FPS, mAP@50 and Raspberry Pi performance are **not measured**.

Correctness: a predicted ID is assigned its first observed nearest GT box identity (IoU > 0.3), which is then frozen. A reused ID is correct when its frozen origin equals the current candidate GT. An unmatched candidate or a reused ID without a prior GT match is unknown, not declared wrong. Correct/total counts all actual ID reuses (unknowns stay in total); it does not hide rejected recoveries. CSV also retains births when lost IDs are available (`new_with_lost`), with new correct only when that GT identity has not already been observed. A frozen origin is a diagnostic convention, not an oracle for later switches.

## Calibration from the decision CSVs

Consider every confirmation with at least one lost ID, including choosing new. Initial births without lost hypotheses are excluded. The probability bin is the maximum of the full cloud distribution. `Top correct` tests the cloud top hypothesis; `tracker correct` tests the final chosen assignment in the same bin. Unknown outcomes are excluded from each fraction and reported separately. The bins are [0.6,0.8), [0.8,0.95], and (0.95,1]; below 0.6 is shown to account for every decision.

| Variant | Top P bin | Decisions | Top correct/evaluable | Fraction top correct | Unknown top truth | Tracker correct/evaluable |
|---|---|---:|---:|---:|---:|---:|
| B | <0.6 | 1 | 0/0 | not evaluable | 1 | 0/0 |
| B | 0.6–0.8 | 4 | 3/3 | 1.000 | 1 | 3/3 |
| B | 0.8–0.95 | 2 | 0/0 | not evaluable | 2 | 0/0 |
| B | >0.95 | 16 | 2/11 | 0.182 | 5 | 2/11 |
| C | <0.6 | 3 | 1/1 | 1.000 | 2 | 1/1 |
| C | 0.6–0.8 | 3 | 2/3 | 0.667 | 0 | 2/2 |
| C | 0.8–0.95 | 3 | 0/0 | not evaluable | 3 | 0/0 |
| C | >0.95 | 14 | 2/10 | 0.200 | 4 | 2/10 |

**The highest-confidence bin is badly miscalibrated:** only 2/11 of B and 2/10 of C evaluable top hypotheses above 0.95 are correct. The 0.8–0.95 bins have no evaluable GT outcomes. Tiny, selected bins cannot establish population calibration; these percentages must not be pitched as reliable identity probabilities.

## Re-entry changes and cost evidence

The cloud term is additive only: base position/size/speed cost + lambda*(-log P(lost ID)). The existing adapter returns infinity below P=1e-6. SkyTracker retains its existing birth cost and reuse margin; it never calls the adapter new_cost. Thus this integration can reject or reorder a plausible old ID, but cannot lower its base cost to rescue an already rejected match. `P(new)` is diagnostic and is not the tracker birth cost. These are observations of the current integration, not a change to the protected tracker.

| Video/frame | A choice | B/C choice | Evidence in both cloud CSVs |
|---|---|---|---|
| Easy / 441 | reuse ID 2 (GT 2) | new ID 3 | Base 2.406378 < reuse threshold 2.6, but P(ID 2)=0.000758934 gives +7.183596; P(new)=0.999241. Correct reuse becomes a wrong birth. |
| Medium / 357 | reuse ID 1 (GT 1) | new ID 3 | Base 2.388845 < 2.6; P(ID 1)=3.287e-100 invokes infinity gate. P(new)=1.0. |
| Medium / 406 | reuse ID 1 (GT 1) | new ID 4 | Cloud-run base costs 2.190900 (ID 1), 2.291629 (ID 3), both <2.6; both cloud probabilities <1e-6, both gated out. Earlier ID histories have already diverged. |
| Hard / 80 | reuse ID 1 (GT 1) | new ID 3 | Base 1.746324 < 2.6; P(ID 1)=3.762e-10 invokes infinity gate. P(new)>0.9999999996. |
| Hard / 782 | reuse ID 2 (origin GT 2, now GT 1: wrong) | B new 7; C reuse 5 (no prior GT origin: unknown) | B: best old ID 5 cost 1.528498+4.044634 > threshold 3.0. C: 1.528498+1.412968=2.941467 <3.0; chooses ID 5 although cloud top is new (0.756580). Texture affects this choice, without improving pooled IDF1. |

Full CSVs contain every confirmation, not only the examples above: frame, chosen ID, event, GT IoU/origin/correctness, top two lost hypotheses plus new, full distribution, cloud top and chosen probabilities, base/additive costs and current reuse threshold. No-cloud CSVs leave cloud posterior fields empty rather than inventing a baseline posterior.

`changed_decisions.csv` records 42 divergent/shared-or-downstream confirmation events across B and C. Frame+candidate IoU >0.3 links simultaneous events. Numeric IDs cannot be treated as the same identity after an earlier fork; the first divergence and frozen GT origins are the stronger evidence. CSV probability/cost logs prove the immediate rejection mechanism; they do not isolate whether motion support, size likelihood or survival mass caused the poor posterior. That diagnosis would require another controlled experiment.

## Extra caches: no GT

Hardware and config unchanged; C uses aligned maps generated from all four extra source videos. Counts cannot establish identity correctness.

| Video | A IDs | A re-entries | C IDs | C re-entries |
|---|---:|---:|---:|---:|
| test_1_20261030_112235_31 | 3 | 7 | 4 | 6 |
| test_2_20260917_183228_615 | 1 | 0 | 1 | 0 |
| test_3_20260917_183228_615 | 1 | 0 | 1 | 0 |
| test_4_20260917_181542_115 | 3 | 5 | 7 | 1 |
| OVERALL | 8 | 12 | 13 | 7 |

Extra overall tracker+cloud mean/p95: A 0.108/0.136 ms; C 0.177/0.370 ms. Not end-to-end.

## PD alignment, demo and verification

Practice maps: 511 / 713 / 1,375 frames, uint8 grids 18x32, 1-based frame arrays, FPS and dimensions exactly matching detection caches. Extra maps: 526 / 748 / 1,891 / 3,929 frames. Source video decode order is detection-cache frame order. Preview videos are excluded. Loader rejects missing, ambiguous, shifted or mismatched map metadata; each grid is converted to float32 /255 and set before each tracker step.

Hard demo: `../_cloud_cache/demo_hard.mp4` relative to the repo root. Variant C, lambda 1.0, 1280x720 at source FPS, all 1,375 frames. Boxes show predicted ID and detector confidence; a re-entry label displays the chosen ID cloud posterior for one second. Fading ghost opacity is normalized particle weight times survival mass. The radar uses sky coordinates with a fixed extent from the camera sweep, current view polygon, active dots and lost-cloud mean rings; particles outside the radar bounds are clipped. Posterior confidence is explicitly diagnostic. The overlay runs through an offline callback, not the tracker hot path. Final render metadata records 1,344 frames with lost ghosts and 9 re-entry labels; the rendered replay MOT SHA-256 matches C exactly. Encoded MP4 was decoded end to end for frame-count/dimension/FPS validation, and event/last-frame images were inspected.

Baseline A MOT files are byte-identical to the existing eval_idlayer replay on all three practice sequences. Synthetic tests cover lambda scaling including zero and infinity, PD normalization/delivery on every frame, shifted map rejection, six-column MOT, an observed re-entry and GT-origin truth, plus no-cloud equivalence. Full project suite: 202 passed (one existing pandas deprecation warning). No protected source changed. Continuation verified git pull and pushed the original cloud branch. The evaluation code and this report are included in the review branch.

Rendering emitted a reproducible NumPy `RuntimeWarning: invalid value encountered in det` at protected `skytrack.py:359` while OpenCV decoding/drawing was active. A warnings-as-errors replay localized the warning; the completed normal render has byte-identical MOT to C. Root cause is UNVERIFIED; numeric-warning handling in the protected tracker is left to its owning workstream.

Potential future work in protected tracker: evaluate a coherent old-vs-new likelihood ratio or explicit birth hypothesis instead of adding an uncalibrated nonnegative lost-only penalty to an independently scaled motion cost. This is a proposal, UNVERIFIED, not implemented or tuned here. Do not change defaults on these evaluation videos.

## Continuation verification

A fresh A/B/C replay reproduced the reported IDF1, MOTA, ID-switch and predicted-ID counts exactly. `scripts/baseline_eval.py --score-dir` independently rescored A. All 202 project tests passed before merging current main; the merged suite passed 243 tests with 2 skips. Timings above refer to the earlier serial measurement; the verification runs were concurrent and are not used for latency claims.

A second recorded backup, `../_cloud_cache/demo_hard_baseline.mp4` relative to the repo root, uses the stronger no-cloud configuration and includes the sky radar. The cloud recording remains an experimental diagnostic.

## Artifacts and reproduction

Raw measurements and decision CSVs are under the external cache directory. Paths below are relative to this report:

- [A raw results](../../_cloud_cache/eval/A/results.json), [B raw results](../../_cloud_cache/eval/B/results.json), [C raw results](../../_cloud_cache/eval/C/results.json).
- [Changed confirmations CSV](../../_cloud_cache/eval/changed_decisions.csv).
- [Hard demo](../../_cloud_cache/demo_hard.mp4) and [render metadata](../../_cloud_cache/demo_hard.json).
- [A Easy decisions](../../_cloud_cache/eval/A/final_test_sample_2_PXL_20261113_155046638_easy.decisions.csv).
- [A Medium decisions](../../_cloud_cache/eval/A/final_test_sample_PXL_20261113_155046638_medium.decisions.csv).
- [A Hard decisions](../../_cloud_cache/eval/A/test_6_hard_PXL_20261113_154422245_hard.decisions.csv).
- [B Easy decisions](../../_cloud_cache/eval/B/final_test_sample_2_PXL_20261113_155046638_easy.decisions.csv).
- [B Medium decisions](../../_cloud_cache/eval/B/final_test_sample_PXL_20261113_155046638_medium.decisions.csv).
- [B Hard decisions](../../_cloud_cache/eval/B/test_6_hard_PXL_20261113_154422245_hard.decisions.csv).
- [C Easy decisions](../../_cloud_cache/eval/C/final_test_sample_2_PXL_20261113_155046638_easy.decisions.csv).
- [C Medium decisions](../../_cloud_cache/eval/C/final_test_sample_PXL_20261113_155046638_medium.decisions.csv).
- [C Hard decisions](../../_cloud_cache/eval/C/test_6_hard_PXL_20261113_154422245_hard.decisions.csv).

Use environment-specific paths via variables; no local absolute paths are embedded in repository files:

```bash
python scripts/cache_pd_maps.py "$PRACTICE_VIDEOS" --cache-dir "$PRACTICE_CACHE" --out "$PD_DIR"
python scripts/cache_pd_maps.py "$EXTRA_VIDEOS" --cache-dir "$EXTRA_CACHE" --out "$PD_EXTRA_DIR"
python scripts/eval_cloud.py --cache-dir "$PRACTICE_CACHE" --videos "$PRACTICE_VIDEOS" --out "$OUT/A" --no-cloud
python scripts/eval_cloud.py --cache-dir "$PRACTICE_CACHE" --videos "$PRACTICE_VIDEOS" --out "$OUT/B" --cloud-weight 1
python scripts/eval_cloud.py --cache-dir "$PRACTICE_CACHE" --videos "$PRACTICE_VIDEOS" --out "$OUT/C" --cloud-weight 1 --pd-maps "$PD_DIR"
python scripts/eval_cloud.py --cache-dir "$EXTRA_CACHE" --no-gt --out "$OUT/extra_A" --no-cloud
python scripts/eval_cloud.py --cache-dir "$EXTRA_CACHE" --no-gt --out "$OUT/extra_C" --pd-maps "$PD_EXTRA_DIR"
python scripts/render_cloud_demo.py --video "$HARD_VIDEO" --cache "$HARD_CACHE" --pd-maps "$PD_DIR" --out "$DEMO_MP4"
python -m pytest -q
```
