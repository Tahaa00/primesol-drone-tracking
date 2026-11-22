# One-command video pipeline

Owner: Taha. Branch: `task/end-to-end`.

Scope: `scripts/run_pipeline.py`, `tests/test_pipeline.py`, this task, README,
STATUS/RESULTS/LEARNINGS/PRESENTATION_LOG; existing optional cloud source,
PD cache utility and synthetic tests restored unchanged from the cloud branch.

Acceptance:
- One command accepts a local detector checkpoint and video, estimates camera motion,
  runs sky ID recovery and writes the per-video [Fara result file](../../../RESULT_FORMAT.md).
- Optional temporal CNN uses a frozen Fara-val model card. Cloud is opt-in.
- Cached replay accepts matching NPZ detections/transforms without detector inference.
- Optional MP4 shows observed boxes/IDs and a sky radar; lost rings are predictions.
- Verify cache output matches the existing tracker and score it with baseline_eval.py.
- Never train locally, modify held-out data or hardcode the number of drones.

Backends: Ultralytics inference and the optional Hailo adapter described in
`docs/archive/tasks/pi-pipeline.md`. Cached replay speed is not detector FPS. CNN remains opt-in until a
completed Colab export is evaluated. Experimental cloud currently worsens practice
IDF1 and remains disabled by default. No existing tracker/stabilizer source changed.
