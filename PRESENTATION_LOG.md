# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-21 14:28 · Located and checked the existing detector exports · Taha (AI: Codex GPT-6)
- **What:** found existing ONNX exports missed by the first search and corrected the deployment handoff.
- **Why it matters:** the detector export is ready for compiler translation once the matching compiler environment is available.
- **Proof:** two ONNX graphs pass structural checks; 576×1024 export matches all six expected detection heads; host tests 44 passed, 4 skipped.
- **Slide idea:** show the verified export before the remaining HEF compilation step.
- **Honest limits:** graph validation does not establish DFC translation, detector accuracy or device compatibility; DFC 3.33 is still missing.

## 2026-11-21 14:22 · Revalidated the Pi fallback and compile handoff · Taha (AI: Codex GPT-6)
- **What:** checked the Pi before restarting work, repeated the stock benchmark and documented the missing custom compile artifacts.
- **Why it matters:** preserves a measured track and monitor fallback and makes the remaining deployment step reproducible.
- **Proof:** Pi 5 + Hailo-8 stock model: 124.61 FPS, 21.71 ms median latency, 683 measured frames; Mac host suite: 44 passed, 4 skipped.
- **Slide idea:** show measured Pi throughput beside the custom detector compile checkpoint still needed.
- **Honest limits:** custom HEF unavailable; DFC 3.33 missing (existing ONNX exports subsequently located); stock placeholder tracker does not measure the full pipeline.

## 2026-11-21 13:03 · Queued Hailo inference with ordered tracking · Taha (AI: Codex GPT-6)
- **What:** added reusable async inference slots, ordered frame delivery, and an optional decoder process; repaired the results table.
- **Why it matters:** removes single-frame submission as a throughput limit while preserving stable tracking order for the track and monitor demo.
- **Proof:** Pi 5 + Hailo-8, stock yolov8s_h8.hef, 1080p practice clip: inference 94 → 303 FPS (chip max 310); full pipeline 73 → 135.9 FPS at inflight 4 (p50 31 / p95 40 ms), 124.5 FPS at inflight 2 (p50 21.7 / p95 26.8 ms). 44 tests passed, 4 skipped.
- **Slide idea:** bar chart sync vs async: 73 → 136 FPS end-to-end on the Pi, chip saturated.
- **Honest limits:** stock COCO model, not our drone HEF; above ~125 FPS the CPU (software H.264 decode + Python, ~300% of 400%) is the limit; --decode-proc gave no gain.

## 2026-11-21 12:08 · Pi benchmark and placeholder stable IDs · Taha (AI: Codex GPT-6)
- **What:** added decode, inference and pipelined tracking benchmarks with stage timings, JSON results and six-column MOT output.
- **Why it matters:** measures where the Pi spends time while we track and monitor, and preserves frame coordinates for scoring.
- **Proof:** Mac arm64/Python 3.13: 27 pytest checks passed; compilation and synthetic-video/fake-device pipeline smoke passed.
- **Slide idea:** show the Pi's measured decode/resize/inference/tracking times beside its MOT output after a device run.
- **Honest limits:** Pi FPS and real HailoRT execution are not measured; tracker is a placeholder and ffmpeg execution was not tested locally.

## 2026-11-21 12:08 · Prepared the Hailo compiler handoff · Taha (AI: Codex GPT-6)
- **What:** added an ONNX-to-HEF script with image calibration, automatic head matching and saved compilation checkpoints.
- **Why it matters:** gives the team a repeatable path to prepare the drone detector for the track and monitor demo.
- **Proof:** 35 tests passed on Mac arm64 with Python 3.10 (repository tests plus temporary compiler checks); Python syntax checks passed.
- **Slide idea:** show the export, calibration and compile checkpoints beside the Pi demo.
- **Honest limits:** DFC and device performance not measured; default-engine NMS is not verified as on-chip.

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
