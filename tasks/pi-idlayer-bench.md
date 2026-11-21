# Task: Pi ID-layer benchmark on ground-truth boxes

Owner: Almoez · Branch: `task/pi-idlayer-bench`

## Goal
Measure what the ID-recovery layer (CameraMotion + SkyTracker) costs per frame on the Raspberry Pi 5 CPU, and how camera correction affects IDs when detections are perfect (gt.txt boxes), so detector errors are excluded.

## Files you may touch
- `scripts/bench_idlayer_gt.py` (new)
- `tasks/pi-idlayer-bench.md`
- `docs/STATUS.md`, `docs/RESULTS.md`, `docs/LEARNINGS.md`, `PRESENTATION_LOG.md`

## Interfaces to respect
- `src/primesol/skytrack.py`, `src/primesol/stabilize.py`, `src/primesol/types.py`: used as they are, not changed.

## Acceptance check
```bash
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt_stab --backfill
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt_nostab --no-stab --backfill
python scripts/baseline_eval.py --score-dir runs/idlayer_gt_nostab --videos <practice-root>
python -m pytest -q tests
```
Expected on the practice videos: pooled IDF1 0.768 (camera correction on) and 0.872 (off); see docs/RESULTS.md.

## Report
Rows and section in docs/RESULTS.md; lessons in docs/LEARNINGS.md.
