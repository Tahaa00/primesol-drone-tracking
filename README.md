# PrimeSol: real-time drone detection and tracking

PrimeSol tracks and monitors drones with stable IDs on **Raspberry Pi 5 + Hailo-8**.
Built for the Fara challenge at the CF Hackathon, 20–22 Nov 2026.
Team: **Taha, Waleed, Marc-Antoine, Almoez**. The hackathon is finished.

## Pipeline

Hailo YOLO **run-1 HEF**, **576×1024** input + frozen score calibration
→ Kalman/Hungarian tracker + ID-recovery layer → motion bridge and active
velocity evidence → causal **CNN trust gate 0.96** → `detection.txt`.

The box/identity output is six columns: `frame,id,left,top,width,height`.
The Pi launcher writes these six fields **plus two measured timestamps**
(`time_got_frame,time_answer`): eight columns in the actual submission file,
including a timing row for empty frames. Frames start at 1; boxes use original
image pixels. See [result format](RESULT_FORMAT.md). Offline replay supports
six-column files. The final [configuration](configs/realtime_cnn.json) uses
realtime output with no additional output-support hold; camera correction and
possibility-cloud experiments are outside the final pipeline.

## Run on the Pi

Connect to **your Pi over SSH**, with an already provisioned release, HailoRT,
run-1 HEF, calibration and CNN model. From that session:

```bash
~/primesol/run-video path/to/video.mp4
```

The launcher takes **one video argument**, writes `detection.txt` beside that
video and exits quietly on success. It is a deployed release launcher, not a
file shipped in this repository. Its invocation is used by the
[demo client](demo_app/pi.py); the [measurement script](scripts/pi/measure_realtime.sh)
resolves its release and uses the shared device lock.

For a controlled timing comparison on the provisioned Pi, from the repo:

```bash
VIDEOS=data/practice bash scripts/pi/measure_realtime.sh \
  --config configs/realtime_cnn.json --cnn-model model/f3/model.onnx \
  --cnn-trust-gate 0.96
```

`VIDEOS` contains sequence folders with `video.mp4`. Model/config paths must
exist on the Pi. `RELEASE` overrides the launcher path and `OUT_ROOT` the
measurement directory. The script compares bounded async queues and synchronous
inference, keeping each run's single `detection.txt` in a fresh directory.
No model weights or compiled models are included here.

## Run the demo app

On the local computer, install the existing demo requirements:

```bash
python3 -m venv .venv-demo
.venv-demo/bin/pip install -r requirements-demo.txt
bash scripts/demo_app.sh
```

Set `PRIMESOL_PI_HOST` in your environment to your Pi's SSH target before starting;
SSH key authentication must already work. Open the local app on port **8501**
(the launcher opens it automatically on macOS). Upload a video to copy it to the
Pi, run the active release and fetch its results. The app displays timing,
boxes and IDs, and renders an annotated MP4 locally. One job runs at a time;
outputs remain in `demo_app_runs/`. Rendering is outside the measured Pi loop.

## Score and evaluate

Install the existing Python requirements in a local virtual environment.
Practice data and model artifacts must be supplied separately.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
python scripts/baseline_eval.py --score-dir runs/final --videos data/practice
python scripts/eval_mot.py --gt data/practice/clip/gt.txt --pred runs/final/clip/detection.txt
python scripts/latency_report.py runs/final/clip/detection.txt
```

The score directory contains `<sequence>/detection.txt`; each practice sequence
contains its video and `gt.txt` or `gt/gt.txt`. Score-only mode accepts timed Pi
output and historical six-/seven-/nine-column files. Missing predictions count
as misses. Metrics use fractions; matching defaults to IoU 0.5.

To reproduce the historical BoT-SORT baseline with supplied Ultralytics weights:

```bash
python scripts/baseline_eval.py --weights weights/best.pt --videos data/practice \
  --tracker configs/botsort_drone.yaml --out runs/baseline/botsort
```

[eval_realtime.py](scripts/eval_realtime.py) runs cached-detection causal sweeps
and prefix checks; it is an offline experiment, not a Pi timing measurement.
[eval_idlayer.py](scripts/eval_idlayer.py) evaluates tracker configurations.
[render_mot_video.py](scripts/render_mot_video.py) draws completed results offline.

## Final results

Practice: **3 clips, 2,599 frames**, realtime pipeline on **Pi 5 + Hailo-8**.

| Evaluation | IDF1 | MOTA | ID switches | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Practice, final realtime + CNN | 0.897 | 0.826 | 1 | — | — |
| Practice, baseline BoT-SORT (MacBook, Apple MPS) | 0.49 | — | 36 | — | — |
| Final hidden videos, scored by Fara | 0.574 | 0.776 | — | 0.98 | 0.79 |

Measured speed is approximately **59–61 FPS**; the recorded hardware row for
`--hailo-inflight 2` is **59.2 FPS**, latency **26.3 / 31.2 / 89.6 ms**
(p50 / p95 / max), or about **26 ms p50**. Back-to-back runs reached the Pi's
soft temperature limit. Hidden-video hardware/timing details were not supplied.
Practice clips informed tuning, so the hidden-video numbers are the independent
ones; **recall/re-entry is the main gap**. Full history: [RESULTS](docs/RESULTS.md).

## Repository map

- `src/` — detector adapters, Kalman/Hungarian tracker, ID recovery and output handling.
- `demo_app/` — local upload UI, Pi client and result viewer.
- `configs/` — final realtime/CNN config, score calibration and historical experiments.
- `scripts/` — pipeline, baseline, scoring, rendering, training and export tools.
- `scripts/run_pipeline.py` — headless Hailo video pipeline and timed submission writer.
- `scripts/run_tracker.py` — historical Ultralytics tracker runner.
- `scripts/baseline_eval.py`, `eval_mot.py`, `eval_realtime.py` — baseline/scoring/replay.
- `scripts/render_mot_video.py`, `latency_report.py` — offline overlays and measured timing.
- `scripts/export.py` — Ultralytics-to-ONNX export.
- `scripts/pi/` — Pi runtime benchmark and realtime measurement script.
- `scripts/hailo/` — Hailo compilation and score calibration; [guide](scripts/hailo/README.md).
- `scripts/case2/` — historical same-ID re-entry benchmark.
- `notebooks/` — detector/CNN training and Hailo compilation workflows.
- `tests/` — regression suite; run `python -m pytest -q tests` in a prepared environment.
- `data/` — data layout notes; datasets and videos are excluded.
- `weights/` — model artifact notes; weights and compiled models are excluded.
- `docs/` — [status](docs/STATUS.md), results, decisions, learnings and training notes.
- `docs/archive/` — historical experiments, research, handoff and task records.
- `cookbook-realtime-detection/` — historical starter recipe; see this README for the final release.
- `.agent/` — local analysis artifacts when present; not required for the release.
- `.github/`, `.githooks/` — repository checks and presentation-log hook.
- [AGENTS.md](AGENTS.md) — assistant rules; `CLAUDE.md` and `GEMINI.md` point to them.
- [skills-ai-workflow.md](skills-ai-workflow.md) — optional team AI workflow.
- [PRESENTATION_LOG.md](PRESENTATION_LOG.md) — presentation evidence and change history.

## Licence

The **Ultralytics export is AGPL-3.0**, as recorded in [RESULTS](docs/RESULTS.md).
Check the applicable upstream licences before reusing exported models or code.
