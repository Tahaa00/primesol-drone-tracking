# Task: Pi Hailo benchmark

Owner: Taha · Branch: `task/hailo-pi`

## Goal
Measure decode, inference and pipelined tracking on Pi 5 + Hailo-8 without torch.

## Files you may touch
- scripts/pi/bench_pi.py
- src/primesol/simple_track.py
- tests/test_simple_track.py
- .agent/report_bench.md
- docs/archive/tasks/hailo-pi.md
- docs/archive/STATUS.md, docs/RESULTS.md, docs/LEARNINGS.md
- PRESENTATION_LOG.md, README.md (required workflow records/index)

## Acceptance check
`python3 -m py_compile scripts/pi/bench_pi.py src/primesol/simple_track.py`
`python3 -m pytest -q tests`

## Report
`.agent/report_bench.md`; hardware performance requires the Pi.
