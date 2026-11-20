# DECISIONS

Short entries: date, decision, why, who. Newest at the bottom.

- 2026-11-20 (Taha): Repo is the team's shared brain. All rules in AGENTS.md; assistant-specific pointer files stay local.
- 2026-11-20 (Taha): Ultralytics YOLO11 + its built-in BoT-SORT/ByteTrack as baseline; custom re-ID gallery on top for re-entry. Why: fastest path to a working, measurable baseline.
- 2026-11-20 (Taha): Shared track record = `Track` in `src/primesol/types.py`; MOT output format = MOTChallenge txt (`frame,id,x,y,w,h,conf,-1,-1,-1`).
