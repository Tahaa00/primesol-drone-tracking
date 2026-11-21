# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-21 12:08 · Training notebook follows the video's real shape and drone count · Taha (AI: Claude Opus 5.5 review, Codex gpt-6.1-sol)
- **What:** the Colab notebook now reads the real width, height and FPS of each test video (first .mp4/.mov/.avi in the folder, no hardcoded `video.mp4`, no assumed 30 fps or 1920x1080) and exports the Hailo ONNX and calibration images in the matching shape (long side 1024, short side rounded up to 32, orientation kept); docs now describe an ID budget that grows with the drones seen at once (cap 10) instead of a fixed 2.
- **Why it matters:** if the finals use portrait, 4:3 or more than 2 drones, the detector input and tracker still fit instead of silently letterboxing or capping IDs.
- **Proof:** notebook loads as JSON and every code cell compiles; shape rule gives 576x1024 (16:9), 1024x576 (portrait), 768x1024 (4:3), 1024x1024 (square), 736x1280 (16:9 at 1280). `python -m pytest -q tests`: 24 passed (Mac arm64, Python 3.13).
- **Slide idea:** none (robustness fix); one line "works on any video shape and 2-10 drones".
- **Honest limits:** notebook not re-run on Colab; no new training, tracking or FPS numbers.
## 2026-11-21 12:05 · One training notebook for the detector, explained for the team · Waleed (AI: Claude)
- **What:** one Colab notebook now fine-tunes YOLOv8s at 1024 px on Fara's data plus external and synthetic drone images, then tracks and scores the three practice videos and exports a 576x1024 ONNX for the Hailo-8; `docs/TRAINING.md` explains every setting in plain words.
- **Why it matters:** the whole team, and Fara, can see exactly what the detector learned from and how it was trained, and the export is already in the shape the Pi needs.
- **Proof:** CPU smoke test on a tiny fake dataset: all cells ran, a simulated disconnect resumed at the right epoch, ONNX export passed the checker. Repo tests: `python -m pytest -q tests` 24 passed (cloud Linux x86, Python 3.13; no code changed). Real training metrics: not measured yet.
- **Slide idea:** a table "what the detector saw": Fara data, Pixel frames x3, external sets, synthetic drones, negatives (birds, planes).
- **Honest limits:** no real-data mAP, tracking scores or Pi FPS yet; YOLO11s (option B) not trained.
## 2026-11-21 10:45 · MOT output trimmed to the 6 columns organisers read · Taha (AI: Claude Opus 5.5 review, Codex gpt-6.1-sol)
- **What:** tracker output is exactly `frame,id,left,top,width,height` (6 columns), as the organisers confirmed only these are read. No confidence, no extra fields, no option to add them.
- **Why it matters:** our submission file matches exactly what the scorer reads, and our own evaluator now scores 6-column predictions against Fara's 9-column gt (motmetrics' loader silently dropped every row of a 6-column file before).
- **Proof:** `python -m pytest -q tests`: 24 passed (Mac arm64, Python 3.13). Eval self-check, identical boxes, 6-column predictions vs 9-column gt for 1, 3 and 7 drones: IDF1 1.000, MOTA 1.000, 0 ID switches. Format check, not a pipeline metric.
- **Slide idea:** none (format fix); fold into the "output matches Fara's scorer" line.
- **Honest limits:** no real tracking metrics yet; Hailo on-device FPS still not measured.
## 2026-11-21 10:24 · MOT output matches Fara format; detector options documented for Hailo-8 · Taha (AI: Claude Opus 5.5 review, Codex gpt-6.1-sol)
- **What:** our tracker now writes results in exactly Fara's ground-truth format (9 columns, boxes clipped to the frame), and both detector options (YOLOv8s default, YOLO11s alternative) are documented on the same path: ONNX → Hailo-8 `.hef` on Raspberry Pi 5 + AI HAT+.
- **Why it matters:** Fara can score our output with their own gt.txt tooling unchanged, and we pick the detector by measuring both on the Pi rather than guessing (Hailo Model Zoo: YOLOv8s ~491 FPS vs YOLO11s ~111 FPS at 640, batch 1; vendor numbers, not ours).
- **Proof:** `python -m pytest -q tests`: 20 passed (Mac arm64, Python 3.13). `scripts/eval_mot.py` on a 9-column gt file against itself: IDF1 100.0%, MOTA 100.0%, 0 ID switches. This is a self-check that the evaluator runs (it crashed on NumPy 2 before), not a pipeline metric.
- **Slide idea:** one line of our output next to one line of Fara's gt.txt: identical format; later, the A-vs-B benchmark table.
- **Honest limits:** detector A vs B not decided; Hailo export, compile and on-device FPS not measured yet; no real tracking metrics yet.
## 2026-11-21 03:35 · Commit hook made executable · Taha (AI: Claude Opus 5.5)
- **What:** the presentation-log commit hook is now stored as executable in git, so it actually runs after `git config core.hooksPath .githooks`.
- **Why it matters:** the evidence trail the final pitch is built from is enforced on every laptop, not just by the GitHub check.
- **Proof:** `git ls-files -s .githooks/pre-commit` shows mode 100755; this commit passed through the hook.
- **Slide idea:** none (process fix).
- **Honest limits:** each clone still has to run `git config core.hooksPath .githooks` once (README says so).
## 2026-11-21 03:30 · Research collated into one report · Taha (AI: Claude Opus 5.5)
- **What:** merged the three separate research reports into one file, docs/research/RESEARCH_REPORT.md, next to the paper list.
- **Why it matters:** one place to look when a CTO asks "where does this idea come from?" or "was this done before?".
- **Proof:** docs/research/ now holds 2 files (PAPERS.md, RESEARCH_REPORT.md, 62 lines). Tests: none in repo (docs only).
- **Slide idea:** the "Were our ideas done before?" table from RESEARCH_REPORT.md §2 as a prior-art slide.
- **Honest limits:** many sources are existence-checked only (marked "exists"); speed numbers in it are from the papers, not measured by us.
## 2026-11-21 03:20 · Annotated research reading list · Taha (AI: Claude Opus 5.5, Codex, Gemini via agy)
- **What:** added docs/research/ with an annotated paper list (what each paper does, how it helps us) and a research report on re-ID gaps and prior art.
- **Why it matters:** every idea we pitch (negative-information "where the drone isn't" map, joint re-entry matching, radar track score) is tied to a cited source, so we can answer "isn't this just radar?" honestly.
- **Proof:** docs/research/PAPERS.md: 40 entries; 9 marked "checked" (page opened), the rest "exists" or unmarked; 4 AI claims found wrong and listed. Tests: none in repo (docs only).
- **Slide idea:** "We borrowed from radar, cell biology and astronomy" with 3 paper logos and the gap quote from 2503.17237.
- **Honest limits:** most papers are existence-checked only; all speed numbers in the reports are not measured.
## 2026-11-20 22:00 · Common team rules, presentation log and commit check · Marc-Antoine (AI: Claude Opus 5.5)
- **What:** shared AI rules, a commit hook and a GitHub check that make every commit add a log entry, a PR template, the AI workflow doc and a cookbook skill.
- **Why it matters:** any new team project can start with the same rules and the same evidence trail in one copy.
- **Proof:** hook test: a commit without a log change was refused (exit 1).
- **Slide idea:** "Our AI rules travel with us: one repo, one hook, one log."
- **Honest limits:** the hook only runs after `git config core.hooksPath .githooks`; no code changed.
