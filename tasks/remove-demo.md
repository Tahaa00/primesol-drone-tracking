# Task: Remove the pipeline's built-in demo video

Owner: Almoez · Branch: `task/remove-demo`

## Goal
Make `run_pipeline.py` headless. Submit the [per-video detection.txt](../RESULT_FORMAT.md). Videos are made separately. Remove `--demo`/`--demo-height` and the radar overlay, and give the team one offline renderer that draws a finished MOT onto its source video. The built-in recording also drew output-support releases (boxes held up to 0.75 s) on the release frame instead of their own frames.

## Files you may touch
- `scripts/run_pipeline.py` (remove demo writer, overlay, radar, `render` stage timing, `demo_size` sidecar key, the two CLI flags)
- `tests/test_pipeline.py`
- `scripts/render_mot_video.py`, `tests/test_render_mot_video.py` (new)
- `README.md`, `weights/README.md`, `tasks/remove-demo.md`, `docs/STATUS.md`, `docs/RESULTS.md`, `docs/DECISIONS.md`, `docs/LEARNINGS.md`, `PRESENTATION_LOG.md`

## Interfaces to respect
- MOT output bytes unchanged for every flag combination; tracker untouched; `src/primesol/types.py` unchanged.
- Historical reports that recorded `--demo` runs stay as written (they describe what was run then).

## Acceptance check
```bash
python -m pytest -q
python scripts/run_pipeline.py --source <medium video> --hef <run1 HEF> --hef-score-calibration configs/run1_score_calibration.json \
  --decoder opencv --hailo-inflight 4 --camera-correction off --motion-bridge on --active-velocity-evidence on \
  --output-min-support-s 0.75 --out tracks.txt          # on the Pi, under the shared lock
python scripts/render_mot_video.py --video <medium video> --mot tracks.txt --out tracked.mp4
```
Gate: same test failures as main only (environment), new tests pass; Pi MOT byte-identical to the same run on main; `--demo` rejected; renderer draws every MOT row on its own frame.

## Report
docs/RESULTS.md section, docs/DECISIONS.md entry, docs/LEARNINGS.md line.
