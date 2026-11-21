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

After cloning, turn the commit hook on once: `git config core.hooksPath .githooks` (every commit then needs an entry in `PRESENTATION_LOG.md`, see `AGENTS.md` §1).

Contract tests: [tests/test_mot_format.py](tests/test_mot_format.py). Stack decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

Hailo compilation: [scripts/hailo/compile_hef.py](scripts/hailo/compile_hef.py),
with setup, commands and NMS limitations in [scripts/hailo/README.md](scripts/hailo/README.md),
and verified continuation state in [scripts/hailo/HANDOFF.md](scripts/hailo/HANDOFF.md).

Pi runtime benchmark (NumPy/OpenCV/HailoRT only): [scripts/pi/bench_pi.py](scripts/pi/bench_pi.py).
Run `python3 scripts/pi/bench_pi.py --mode full --hef drone.hef --video clip.mp4 --decoder ffmpeg --decode-scale --frames 300 --out mot.txt --json results.json`.
Use `--mode decode --video clip.mp4` to compare OpenCV and ffmpeg, or `--mode infer --hef drone.hef` for inference only.
Warmup defaults to 30 additional frames; measurements exclude warmup, while MOT output includes it.
Full mode defaults to ffmpeg with HEF-sized letterboxing and async InferModel with `--inflight 4`; latency includes queue waits and MOT writes.
Use `--decode-proc` for decoding in a child process with shared frame slots, `--inflight 1/2/4/8` to sweep concurrency, and `--sync` for the blocking InferVStreams baseline.
Use `--decoder opencv` or `--decoder ffmpeg --no-decode-scale` for native-resolution decode.
Async infer time is submission to callback; NMS conversion is measured under postprocessing.
Measured on Pi 5 + Hailo-8 (stock yolov8s_h8.hef): `--inflight 2` 124.5 FPS (p50 21.7 ms), `--inflight 4` 135.9 FPS (p50 31 ms); `--decode-proc` gave no gain.
The HEF must expose one NHWC image input and one HAILO_NMS_BY_CLASS output; RGB bytes are submitted to inference.
Stock multi-class HEFs track all classes together; use the one-class drone HEF for the drone demo.
Placeholder tracker: [src/primesol/simple_track.py](src/primesol/simple_track.py); synthetic ID tests: [tests/test_simple_track.py](tests/test_simple_track.py).
Task scope: [tasks/hailo-pi.md](tasks/hailo-pi.md). Stock-model Pi throughput is measured in docs/RESULTS.md; custom drone HEF performance remains unmeasured.
