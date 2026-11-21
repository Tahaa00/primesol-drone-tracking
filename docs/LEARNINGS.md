# LEARNINGS

Dated one-liners. Append, never rewrite. Format: `- YYYY-MM-DD (who): lesson`

## Carried over from KI-Hackathon (19 Nov 2026, won)
- 2026-11-19 (Taha): The live demo wins. Build the offline fallback in sprint 1: pre-recorded video + cached detections/tracks that replay without GPU.
- 2026-11-19 (Taha): Contracts first. Interfaces, data formats and task files land on main before workers start.
- 2026-11-19 (Taha): One lead merges. Max 3 parallel workers, never two on the same files.
- 2026-11-19 (Taha): Per-worker worktree `../wt-<name>` on branch `task/<name>`; claim in STATUS.md first.
- 2026-11-19 (Taha): Re-run every bug a reviewer claims before fixing it; many claims are wrong.
- 2026-11-19 (Taha): Feature freeze 45 min before the pitch; then only fixes, rehearsal, backup recording.
- 2026-11-19 (Taha): In cloud sessions, set git author before the first commit.
- 2026-11-19 (Taha): Ask the CTOs early (Sat 11am session) and turn each feedback point into a task file.
- 2026-11-19 (Taha): Write docs/HANDOFF.md by midday Saturday so anyone can take over as lead.

## This hackathon
- 2026-11-21 (Taha): Annotated reading list (what each paper does, how it helps us, checked vs exists-only, claims found wrong) is in docs/research/PAPERS.md; collected findings (gaps, prior art) in docs/research/RESEARCH_REPORT.md.
- 2026-11-21: synthetic copy-paste frames (1:1 with real) did not raise F1 on held-out real clips (0.946→0.933, 0.749→0.742); they raise recall but cost precision. Use the generator as a stress test, not as training data, until blur/sharpness match better. (synth night run)
