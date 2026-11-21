# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |
| 2026-11-21 | v8s_mac best.pt + ByteTrack (configs/bytetrack_drone.yaml), imgsz 832, conf 0.1, 3 practice videos overall | MacBook, Apple MPS | 67.5 | not measured | 0.373 | 0.658 | 51 | `scripts/baseline_eval.py`; 72 pred IDs vs 6 GT IDs; P 0.907 R 0.749 |
| 2026-11-21 | same + BoT-SORT (configs/botsort_drone.yaml), imgsz 832 | MacBook, Apple MPS | 48.0 | not measured | 0.487 | 0.724 | 36 | 63 pred IDs vs 6; P 0.879 R 0.851 |
| 2026-11-21 | same + ByteTrack, imgsz 1024 | MacBook, Apple MPS | 52.8 | not measured | 0.363 | 0.668 | 51 | 81 pred IDs vs 6; no gain over 832 |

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
