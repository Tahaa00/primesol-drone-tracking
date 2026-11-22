# Task: Pi ID-layer benchmark; camera correction off by default

Owner: Almoez · Branch: `task/pi-idlayer-bench`

## Goal
Measure what the ID-recovery layer (CameraMotion + SkyTracker) costs per frame on the Raspberry Pi 5 CPU, and whether camera correction helps IDs, using gt boxes (perfect detections) and gt boxes with simulated detector errors. If camera correction off scores better, make off the default.

## Files you may touch
- `scripts/bench_idlayer_gt.py` (new)
- `scripts/eval_idlayer.py` (`--camera-correction off|on`, default off)
- `tests/test_skytrack.py` (evaluator tests)
- `docs/archive/tasks/pi-idlayer-bench.md`
- `docs/archive/STATUS.md`, `docs/RESULTS.md`, `docs/LEARNINGS.md`, `docs/DECISIONS.md`, `PRESENTATION_LOG.md`

## Interfaces to respect
- `src/primesol/skytrack.py`, `src/primesol/stabilize.py`, `src/primesol/types.py`: used as they are, not changed.
- Cache contract of `scripts/eval_idlayer.py` unchanged; cached T/blind are only ignored when camera correction is off.

## Acceptance check
```bash
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt --backfill
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt_stab --camera-correction on --backfill
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_noisy0 --backfill --noise-seed 0
python scripts/baseline_eval.py --score-dir runs/idlayer_gt --videos <practice-root>
python -m pytest -q tests
```
Expected on the practice videos (perfect boxes): pooled IDF1 0.872 (off, default) and 0.768 (on); see docs/RESULTS.md.

## Report
Rows and sections in docs/RESULTS.md, decision in docs/DECISIONS.md, lessons in docs/LEARNINGS.md.
