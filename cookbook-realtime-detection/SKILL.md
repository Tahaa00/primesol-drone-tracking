---
name: cookbook-realtime-detection
description: "Cookbook: Run and extend a real-time object detection + tracking pipeline (detector, ByteTrack, Kalman, zone events, alerts) on video or webcam. Use when building drone/UAV or object tracking demos (yolo, bytetrack, sahi, tracking). Not for offline image classification or model training from scratch."
metadata:
  version: "0.5"
  status: draft
  updated: "2026-11-20"
---

# Cookbook: Real-Time Detection + Tracking

> **Purpose:** Get from zero to a running detect → track → predict → event → alert pipeline in minutes, then swap in better models/data.
> **Not for:** training a detector from scratch, offline classification, cloud video APIs.

## Ingredients
- Python 3.12, a `starter/` pipeline folder (not included in this repo) (`track.py`, `make_sample_video.py`, `summarize_run.py`, `alerts.py`, `tests/`). The starter is YOLO-only (Ultralytics); RF-DETR is not wired in.
- Network for first run (pip + model weights from Ultralytics GitHub).
- Optional NVIDIA GPU (CUDA torch build); CPU works.

## Recipe
1. **Set up env** — in `starter/`:
   `python -m venv .venv` → `.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` → `.venv/Scripts/pip install -r requirements.txt` (includes `pytest`). Linux/macOS: use `.venv/bin/` instead of `.venv/Scripts/`.
   - ✔ `.venv/Scripts/python -c "import ultralytics, cv2"` runs.
2. **Offline smoke test (no weights)** — `python make_sample_video.py` then
   `python track.py --source data/sample.mp4 --detector synthetic --zone 200,150,440,330 --out out/demo.mp4 --events out/events.jsonl --max-frames 300`
   - ✔ `python summarize_run.py out/events.jsonl out/metrics.json --gt data/sample_gt.json` → tracks ≥ 2, ID switches printed, ≤ 10 lines.
3. **Tests** — `python -m pytest -q tests -p no:cacheprovider` → all pass.
4. **Real model** — `python track.py --source data/sample.mp4 --max-frames 120 --out out/yolo.mp4` (downloads `yolo26n.pt`, falls back to `yolo11n.pt`). Webcam: `--source 0`.
   - ✔ `out/metrics.json` shows `"model": "yolo26n.pt"` and frames = 120.
5. **Tiny targets** — add `--sahi` (sliced inference). Slower, but much better on few-pixel objects.
6. **Alerts, LLM only on events** — `python alerts.py out/events.jsonl --llm` prints one prompt per event. Never send frames to an LLM.
6b. **Risk + evidence** — risk score per track is on by default (`--no-risk` off); then `python evidence.py out/events.jsonl --video out/demo.mp4 --out out/incidents/` and `python evidence.py --verify out/incidents/`.
   - ✔ Verify prints `OK, chain head …`; editing any incident file makes it print `BROKEN` and exit 1.
6c. **False alarms + live input** — `--confirm 3/5` (default) hides tracks until seen 3 of 5 frames; `tentative_dropped` in metrics counts suppressed blips. Webcam/RTSP sources read newest-frame-only (`--no-drop` to disable); overlay shows FPS and latency.

6d. **Bearing + report** — add `--hfov 60 --heading 45` (camera FOV, compass heading) so events carry `az`, `el`, `range_m`, `range_band_m`; then `python report.py --events out/events.jsonl --metrics out/metrics.json --incidents out/incidents/ --video out/demo.mp4 --out out/report.html` for one offline page for judges.

6e. **ETA + drone-vs-bird** — with `--zone`, each track gets a time-to-zone estimate (least-squares velocity + ray/box), one `zone_eta` event when ETA <= `--eta-alert` (3 s). `--tracks out/tracks.csv` logs per-frame boxes; `track_features.py` → features per track; `classify_tracks.py` (sklearn RandomForest, CV report).
   - ✔ `summarize_run.py` prints `Tentative dropped` and `Mean latency`.
7. **Real data** — fine-tune on a drone dataset (check its license first), then `--model path/to/best.pt`.
8. **Speed** — `yolo export model=best.pt format=onnx` (TensorRT on Jetson). Measure FPS yourself; public numbers are rarely on your hardware.

## Taste (Definition of Done)
- [ ] Step 2 summary shows tracks and events; `out/demo.mp4` plays with boxes, IDs, trails.
- [ ] Tests green.
- [ ] Real-model run writes metrics with the model name.
- [ ] Numbers in slides come from `summarize_run.py`, not from reading logs.

## Pitfalls
- Sandboxed AI agents (e.g. Codex) can't download weights (proxy refused): run the real-model step outside the sandbox or provide a local `.pt` path.
- Ultralytics auto-installs `lap` for tracking on the first `track()` call and asks for a restart: keep `lap` in `requirements.txt`.
- A cheap coding model first produced dense one-liner code and a wrong metric label (`model` = yolo in synthetic mode): review once against concrete findings; a second round fixed both (4 → 9 tests).
- Custom `tmp_path` fixtures that reuse a fixed folder must wipe it first, or a second test run sees old output (failed once on 2026-11-20).
- Folders created by a sandboxed coding agent (Codex) can be undeletable for Python (`WinError 5`): test fixtures should create a fresh unique folder per run instead of wiping an old one.
- `mean_fps` includes model load and warm-up; quote `mean_latency_ms` for per-frame speed (yolo26n CPU: 52 ms/frame, 2026-11-20).
- A hash chain alone is not proof: anyone can rewrite all files and hashes. Store the printed chain head outside the folder.
- A COCO-pretrained model on synthetic "drones" is only a smoke test: fine-tune before showing accuracy.
- Licenses (YOLO = AGPL-3.0, RF-DETR, DEIMv2, datasets): see `research.md` and decide before building the pitch around one.

## Measured (2026-11-19, laptop, CPU torch)
- Synthetic detector: ~230 FPS, 4 tracks, 0 ID switches on 300 frames.
- yolo26n on CPU: ~13.6 FPS (120 frames, 3 tracks).

## Changelog
- 2026-11-20 v0.5 — ETA to zone (sample at 30 fps: predicted 0.9 / 2.8 / 2.9 s vs actual 0.83 / 2.4 / 3.0 s), track features + classifier; 44/44 tests. CPU benchmark: ONNX/OpenVINO only 0-30 % faster than PyTorch on Ryzen 5800H, noisy -> not worth it.
- 2026-11-20 v0.4 — bearing/range (`--hfov`, verified against a reference script) and HTML run report; 32/32 tests; ASCII "deg" instead of the degree sign (Windows console and cv2.putText garble it).
- 2026-11-20 v0.3 — confirmation gate, latest-frame reader, latency overlay (19/19 tests); motion_confirm.py; sandbox-ACL fixture pitfall.
- 2026-11-20 v0.2 — risk score + evidence packages (17/17 tests, 6 incidents on the sample, tamper test exit 1); chain head anchor; fixture cleanup pitfall.
- 2026-11-19 v0.1 — created from the verified hackathon starter pipeline (9/9 tests, synthetic + yolo26n runs).
