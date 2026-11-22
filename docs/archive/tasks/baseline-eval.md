# Task: baseline evaluation
Owner: Taha · Branch: `agent/baseline-eval`

## Goal
Evaluate YOLO weights with ByteTrack or BoT-SORT, or score saved MOT predictions on discovered practice videos.

## Files you may touch
- scripts/baseline_eval.py
- src/primesol/evaluation.py
- tests/test_baseline_eval.py
- README.md
- PRESENTATION_LOG.md
- docs/archive/STATUS.md
- docs/RESULTS.md
- docs/LEARNINGS.md
- docs/archive/tasks/baseline-eval.md

## Acceptance check
Run the full pytest suite and the requested practice-video evaluation. Verify eight-column video results and compatibility with historical six-column predictions. Do not commit.
