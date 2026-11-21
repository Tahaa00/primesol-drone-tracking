# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |
| 2026-11-21 | v8s_mac best.pt + ByteTrack (configs/bytetrack_drone.yaml), imgsz 832, conf 0.1, 3 practice videos overall | MacBook, Apple MPS | 67.5 | not measured | 0.373 | 0.658 | 51 | `scripts/baseline_eval.py`; 72 pred IDs vs 6 GT IDs; P 0.907 R 0.749 |
| 2026-11-21 | same + BoT-SORT (configs/botsort_drone.yaml), imgsz 832 | MacBook, Apple MPS | 48.0 | not measured | 0.487 | 0.724 | 36 | 63 pred IDs vs 6; P 0.879 R 0.851 |
| 2026-11-21 | same + ByteTrack, imgsz 1024 | MacBook, Apple MPS | 52.8 | not measured | 0.363 | 0.668 | 51 | 81 pred IDs vs 6; no gain over 832 |
| 2026-11-21 | Possibility cloud defect regressions; 10 clouds × 256 ghosts, 10 candidates/detections, mean over 200 calls | Local macOS arm64 CPU (model unavailable in sandbox), Python 3.13 | not measured | not measured | not measured | not measured | not measured | 93 tests passed; step 1.303 ms, posterior 0.177 ms, combined 1.480 ms; texture map 0.097 ms. Active-observation mass/spread agreement tested at 9.4, 18.25, 30 FPS over 24 seeds. Synthetic only; Pi runtime and real tracking quality unmeasured. |
