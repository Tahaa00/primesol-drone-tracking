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

Current detector training run (YOLOv8s, Colab A100): [notebooks/train_yolo_colab_v4.ipynb](notebooks/train_yolo_colab_v4.ipynb), explained for the team in [docs/TRAINING.md](docs/TRAINING.md).

After cloning, turn the commit hook on once: `git config core.hooksPath .githooks` (every commit then needs an entry in `PRESENTATION_LOG.md`, see `AGENTS.md` §1).

Contract tests: [tests/test_mot_format.py](tests/test_mot_format.py). Stack decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Baseline evaluation

```bash
python scripts/baseline_eval.py --weights weights/best.pt --videos data/practice --tracker configs/bytetrack_drone.yaml
python scripts/baseline_eval.py --weights weights/best.pt --videos data/practice --tracker configs/botsort_drone.yaml
python scripts/baseline_eval.py --score-dir runs/baseline/best_832 --videos data/practice
```

Each sequence folder should contain `video.mp4` (preferred), or a single other `.mp4`, `.avi`, or `.mov` video; `preview*` files are ignored. Optional ground truth is `gt/gt.txt` or `gt.txt`. Outputs default to `runs/baseline/<weights stem>_832`: six-column MOT files, `results.md`, and `results.json`. Missing GT produces timing only.

Both tracker configs load in Ultralytics 8.3.253 without changing tuning. Reports record the tracker config path and its YAML `tracker_type`.

Score-only mode requires `--score-dir DIR` instead of `--weights` and skips inference. Supply `<sequence folder>.txt` files with 6, 7, or 9 comma-separated MOT columns (`frame,id,left,top,width,height[,conf[,cls,vis]]`). Empty or missing predictions count as all misses for sequences with GT. The same metric code scores both modes; FPS and latency display `-` in score-only mode. Its default output is `runs/baseline/score_<dirname>`, and the report header records `score_dir` instead of weights.

Options: `--tracker configs/bytetrack_drone.yaml --out runs/baseline/example --imgsz 832 --conf 0.1 --device auto --iou 0.5`. Add `--save-video` for annotated MP4s. Auto device selects MPS, then CUDA, then CPU. FPS includes decode, inference, tracking and MOT writing; the first ten frames per sequence are excluded unless the video has ten frames or fewer. Annotation and encoding are excluded. Overall scores aggregate GT sequences with motmetrics; overall timing includes every sequence. Metrics use fractions, and MOTP is mean matched IoU distance (lower is better).

Implementation: [scripts/baseline_eval.py](scripts/baseline_eval.py), [src/primesol/evaluation.py](src/primesol/evaluation.py). Regression tests: [tests/test_baseline_eval.py](tests/test_baseline_eval.py). Task: [tasks/baseline-eval.md](tasks/baseline-eval.md).

## Possibility-cloud measurement and offline demo

[scripts/eval_cloud.py](scripts/eval_cloud.py) reuses detection/camera caches and the existing scorer. It accepts the ID-layer evaluator's inputs plus `--cloud-weight` (default 1), `--pd-maps DIR` and `--no-cloud`; outputs are six-column MOT, per-sequence decision CSVs and `results.json`. The cloud adds a lost-ID cost to the existing tracker; its new-ID posterior is diagnostic. Use `--no-gt` for unlabelled caches.

[scripts/cache_pd_maps.py](scripts/cache_pd_maps.py) skips preview videos and accepts `--cache-dir DIR` to validate source FPS, dimensions and frame counts against detection caches. Maps include frame alignment metadata and stay outside the repository. [scripts/render_cloud_demo.py](scripts/render_cloud_demo.py) takes `--video`, `--cache`, `--pd-maps` and `--out` for an offline 720p overlay with ID/confidence boxes, weighted lost-ID ghosts, one-second re-entry labels and a sky-coordinate radar. Drawing is outside tracker timing.

[tests/test_eval_cloud.py](tests/test_eval_cloud.py) covers weighting, per-frame normalized PD delivery, alignment rejection, decision truth and baseline equivalence. Measured ablations are recorded in [docs/RESULTS.md](docs/RESULTS.md); the detailed [evaluation report](docs/CLOUD_EVALUATION.md) records CSV evidence and calibration. Large raw artifacts remain local and are not bundled with the PR. Current measurements show worse identity recovery with cloud enabled; keep the no-cloud default.
