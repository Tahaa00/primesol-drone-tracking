# DECISIONS

Short entries: date, decision, why, who. Newest at the bottom.

- 2026-11-20 (Taha): Repo is the team's shared brain. All rules in AGENTS.md; CLAUDE.md and GEMINI.md just point to it.
- 2026-11-20 (Taha): Ultralytics YOLO11 + its built-in BoT-SORT/ByteTrack as baseline; custom re-ID gallery on top for re-entry. Why: fastest path to a working, measurable baseline.
- 2026-11-20 (Taha): Shared track record = `Track` in `src/primesol/types.py`; MOT output format = MOTChallenge txt (`frame,id,x,y,w,h,conf,-1,-1,-1`).
- 2026-11-21 (Taha): Fara MOT output = exactly 9 columns matching `gt.txt`: `frame,id,left,top,width,height,1,1,1`, 1-based frames, two decimal places for boxes, clipped to the image, empty boxes omitted; supersedes the 10-column entry. `Track.to_mot(img_w=None, img_h=None)` returns a line or `None`.
- 2026-11-21 (Taha): MOT 9-column format is DECIDED (entry above). Detector choice is OPEN: option A YOLOv8s (default in code; [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_object_detection.rst) ~491 FPS on Hailo-8 at 640×640, batch 1) vs option B YOLO11s (~111 FPS there; possibly more accurate, compile path less proven). Both go Ultralytics .pt → static ONNX (opset 11, 576×1024) → Hailo Dataflow Compiler on x86 Linux (Colab) → `.hef` on Raspberry Pi 5 + AI HAT+. Decide after benchmarking both on the Pi (FPS + mAP@50 on held-out data). Model Zoo numbers are vendor benchmarks, not ours. TensorRT is dropped only because it runs on NVIDIA GPUs/Jetson, not on the Hailo-8 / Pi 5 we were given. Ultralytics' [LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) is AGPL-3.0.
