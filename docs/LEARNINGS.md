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
- 2026-11-21 (Taha): Output is exactly 6 columns frame,id,left,top,width,height (organisers, 21 Nov); gt.txt has 9; clip xyxy corners before computing width/height and skip boxes with no image overlap.
- 2026-11-21 (Taha): motmetrics 1.4.0 loads Fara nine-column files, but full IoU evaluation fails with NumPy 2 because it calls removed np.asfarray; validate evaluation with NumPy 1.26 on Python 3.11.
- 2026-11-21 (Waleed): Colab Pro does not keep running after the tab closes (only Pro+ does), so keep the training tab open on an awake laptop. Rates seen on 21 Nov: A100 about 6.8 compute units/h, T4 about 1.2/h; G4 is listed but was not available, H100 not offered on Pro.
