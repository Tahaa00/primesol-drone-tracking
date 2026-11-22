# Task: Re-entry edge evidence

Owner: Almoez · Branch: `task/reentry-edge`

## Goal
Raise same-ID returns (Case 2) without lowering IDF1, using where a drone left and came back: drones that leave through an image edge usually return through the same edge, and boxes cut by that edge have unreliable sizes.

## Files you may touch
- `src/primesol/skytrack.py` (edge exit/entry memory, same-edge bonus, same-edge size gate; defaults)
- `tests/test_skytrack.py`
- `scripts/study_reentry_edge.py`, `configs/reentry_edge_study.json` (new)
- `docs/archive/tasks/reentry-edge.md`, `docs/archive/STATUS.md`, `docs/RESULTS.md`, `docs/DECISIONS.md`, `docs/LEARNINGS.md`, `PRESENTATION_LOG.md`

## Interfaces to respect
- `src/primesol/types.py` unchanged; six-column output unchanged; `edge_margin_px=0` restores the previous tracker exactly.

## Acceptance check
```bash
python scripts/study_reentry_edge.py . <practice-root> <cal500-cache-dir> runs/edge_study
python scripts/eval_idlayer.py --cache-dir <cal500-cache-dir> --videos <practice-root> --out runs/edge_default
python -m pytest -q tests
```
Gate: on the exact cal500 caches the default must not lower pooled IDF1 or MOTA, must not add ID switches or IDs, and must raise same-ID returns; simulations and leave-one-video-out must not get worse; the actual-Pi pipeline must reproduce the cache result.

## Report
docs/RESULTS.md section, docs/DECISIONS.md entry, docs/LEARNINGS.md lines.
