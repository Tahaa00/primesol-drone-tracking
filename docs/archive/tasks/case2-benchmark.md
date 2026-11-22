# Case 2 re-entry benchmark

Waleed owns `task/case2-benchmark`.

## Goal

Give the team a repeatable way to test whether a returning drone keeps the
original ID. Replay BoT-SORT and SkyTracker on the same YOLO detections and
score all trackers against the same labeled returns.

## Scope

- `scripts/case2/` for the runner, return scorer, setup guide, and AI handoff prompt.
- `tests/test_case2_benchmark.py` for the fixed return count and identity scoring.
- `README.md`, `docs/archive/STATUS.md`, `docs/RESULTS.md`, `docs/LEARNINGS.md`, and
  `PRESENTATION_LOG.md` for the project index, review status, and measured evidence.

## Acceptance

Run the project tests. Check the benchmark against the three labeled practice
videos with an existing checkpoint. Verify that all trackers use the same
detections and the same list of labeled returns. Record the checkpoint and
hardware with the results. Treat replay quality and live Pi throughput as
separate measurements.
