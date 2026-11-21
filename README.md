# PrimeSol: real-time drone detection + tracking

CF Hackathon 2026, Fara Technologies challenge. Detect drones at high FPS and keep a consistent ID per drone.

Detector: OPEN, decide after benchmark on the Pi. Option A: YOLOv8s (default in code; Hailo Model Zoo ~491 FPS on Hailo-8 at 640, batch 1). Option B: YOLO11s (Model Zoo ~111 FPS; possibly more accurate, compile path less proven). Both go Ultralytics .pt -> ONNX -> Hailo DFC -> .hef.
Deployment target: static ONNX (opset 11, height 576 × width 1024) → Hailo-8 `.hef` on Raspberry Pi 5 + AI HAT+. TensorRT is not used: it runs only on NVIDIA GPUs/Jetson, not on the Hailo-8.
Compile ONNX with the Hailo Dataflow Compiler on x86 Linux (Colab); compilation runs there, not on the Pi or Mac.
Tracking: BoT-SORT/ByteTrack → re-ID gallery for re-entry → MOT eval. The current Python demo uses Ultralytics weights; Hailo runtime integration and device FPS are not measured yet.

Fara output is exactly `frame,id,left,top,width,height` (six columns, nothing else: no confidence, no extra fields, no option to add them); organisers confirmed only these six are read. Output uses 1-based frames and two decimal places for boxes. Boxes are clipped to each frame; empty boxes are omitted. Track count is unrestricted.

Export: `python scripts/export.py --weights weights/best.pt --imgsz 576,1024`.
Tests: `python -m pytest -q tests` (install pytest separately).
Ultralytics uses [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

Start with [AGENTS.md](AGENTS.md). Results: [docs/RESULTS.md](docs/RESULTS.md).

Current detector training run (YOLOv8s, Colab A100): [notebooks/train_yolo_colab_v3.ipynb](notebooks/train_yolo_colab_v3.ipynb), explained for the team in [docs/TRAINING.md](docs/TRAINING.md).

After cloning, turn the commit hook on once: `git config core.hooksPath .githooks` (every commit then needs an entry in `PRESENTATION_LOG.md`, see `AGENTS.md` §1).

Contract tests: [tests/test_mot_format.py](tests/test_mot_format.py). Stack decisions: [docs/DECISIONS.md](docs/DECISIONS.md).
