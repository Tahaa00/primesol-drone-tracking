# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| | baseline yolo11n pretrained + bytetrack | | | | | | | |
| 2026-11-21 | train_value, medium clip: real-only, yolo26n, 3 epochs, 1 seed | RTX 3050 Ti 4 GB | not measured | not measured | 0.65 | not measured | not measured | F1 0.913; clip-medium test, v6 assets did not come from this clip |
| 2026-11-21 | train_value, medium clip: real + 10 % synthetic (v6), same budget | RTX 3050 Ti 4 GB | not measured | not measured | 0.96 | not measured | not measured | F1 0.958; 1 seed, gaps of 0.02-0.05 may be noise, recall barely moves |
| 2026-11-21 | train_value, hard clip: real-only, same budget | RTX 3050 Ti 4 GB | not measured | not measured | 0.61 | not measured | not measured | F1 0.756; baseline for the only fair hard arm |
| 2026-11-21 | train_value, hard clip: pretrain on foldB synthetic, fine-tune on real | RTX 3050 Ti 4 GB | not measured | not measured | 0.76 | not measured | not measured | F1 0.776; foldB excludes hard-clip crops; v6/scene hard-clip cells are leaked and invalid |
| 2026-11-24 | ml.genopt smoke: 2D generator, 5 trials + resume to 6, 3 clips/trial, 400 crops, 8 Halmstad tune clips | CPU (RTX 3050 Ti idle) | not measured | not measured | not measured | not measured | not measured | proxy only: best crop AUROC 0.993, size KS 0.357, ~45 s/trial, 3/6 pruned (too few crops) |
| 2026-11-24 | DroneSynth (Unreal 5.8) crossing.yaml, 30 frames 640x360, render + post | RTX 3050 Ti Laptop | not measured | not measured | not measured | not measured | not measured | 50-58 s per clip incl. editor start; 60 GT boxes from object-ID pass |
