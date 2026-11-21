# Rules for AI assistants (Claude, Codex, Gemini, Copilot, Cursor …)

Read this before you change anything in this repo.

## 1. Presentation log rule (mandatory, every commit)

Every commit that changes code, data or docs must also add **one entry** at the top of `PRESENTATION_LOG.md`. The final presentation is built from this file, so write for the judges, not for developers.

Entry template (copy it, fill every line, keep it under 8 lines):

```markdown
## YYYY-MM-DD HH:MM · <short title> · <who> (AI: <tool + model, or "none">)
- **What:** one sentence, plain English.
- **Why it matters:** for the judges / for fara ("track and monitor", false alarms, evidence, speed).
- **Proof:** a number you measured (FPS, ms/frame, tests passed, MOTA, false alarms/min) or a file (screenshot, clip, report.html).
- **Slide idea:** one line: what to show on a slide or in the demo.
- **Honest limits:** what it does NOT do yet (optional, but say it if it matters).
```

Rules for the entry:
- Only measured numbers. If you did not measure it, write "not measured".
- Never write "intercept", "kill", "shoot down" or "neutralise". We **track and monitor**.
- Name the AI tool you used (e.g. "Claude Sonnet", "Codex gpt-6-luna", "Gemini via agy") so we can show how we worked.
- Small fixes (typos, formatting) may be grouped into one entry: `- **What:** small fixes (n files)`.

The git hook in `.githooks/pre-commit` and the GitHub check in `.github/workflows/presentation-log.yml` refuse commits / pull requests that change files but not `PRESENTATION_LOG.md`. Emergency bypass for one commit: `PRESLOG_SKIP=1 git commit …`, and add the entry in the next commit.

## 2. Other rules

- Run the project's tests before committing (e.g. `python -m pytest -q`). Report the count in the log entry.
- Check licences before adding a model, dataset or library (read the LICENSE file). Say so openly if something is AGPL or research-only.
- Fact-check AI research against the primary source (repo, LICENSE file, paper, official page) before it goes into a doc. Mark anything unchecked as UNVERIFIED.
- No personal data, no API keys, no local paths (`C:/Users/...`) in committed files.
- Index of all files: `README.md`. How we work with AI: `skills-ai-workflow.md`.

## 3. Team workflow (PrimeSol)

Team PrimeSol (Taha, Waleed, Marc-Antoine, Almoez). CF Hackathon 20–22 Nov 2026, Fara challenge:
real-time drone detection + tracking with **stable IDs** (fast motion, close passes, leave/re-enter frame).
**Goal: win.** A stable live demo with hard numbers beats extra features.

### Read first, every session
1. `git pull`
2. `docs/STATUS.md` (who is doing what), `docs/LEARNINGS.md`, `docs/DECISIONS.md`
3. Your task file in `tasks/`

### Stack
- Python 3.11, Ultralytics YOLO fine-tuned on drone data → `src/primesol/detect.py`
- Detector: OPEN, decide after benchmark on the Pi. Option A: YOLOv8s (default in code; Hailo Model Zoo ~491 FPS on Hailo-8 at 640, batch 1). Option B: YOLO11s (Model Zoo ~111 FPS; possibly more accurate, compile path less proven). Both go Ultralytics .pt -> ONNX -> Hailo DFC -> .hef.
- Tracking: BoT-SORT / ByteTrack via Ultralytics trackers, configs in `configs/` → `src/primesol/track.py`
- Video submission output follows [RESULT_FORMAT.md](RESULT_FORMAT.md). The Pi submission command writes exactly one file, `detection.txt`, beside each source video, with all eight fields and at least one row per frame. Capture and answer times come from the run. Offline box-only replay files and nine-column ground truth remain valid evaluation inputs.
- Re-ID gallery for re-entry → `src/primesol/reid.py`
- Export: static ONNX (opset 11, height 576 × width 1024) → Hailo-8 `.hef` on Raspberry Pi 5 + AI HAT+; compile with the Hailo Dataflow Compiler on x86 Linux (Colab), not on the Pi or Mac
- Training: Colab (`notebooks/finetune_colab.ipynb`), weights never committed

### How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_tracker.py --source path/to/video.mp4 --weights weights/best.pt --tracker configs/botsort_drone.yaml --show
python scripts/eval_mot.py --gt path/to/gt/gt.txt --pred path/to/detection.txt
```

### Workflow
- Claim a task in `docs/STATUS.md` **before** starting. Never two people/agents on the same files.
- One branch per task: `task/<name>`, ideally in its own worktree `../wt-<name>`.
- Only touch the files your task file lists. Need another file? Note it in STATUS.md and ask the lead.
- Open a PR into `main`. **Only the lead merges.** No direct pushes to `main` except docs/STATUS.md updates.
- Before committing in a cloud session: set git author (`git config user.name/user.email`).
- Commit messages, PRs and files never name the tool that wrote them: no co-author or "generated with" trailers.
- Every measured result goes into `docs/RESULTS.md` (run, hardware, end-to-end FPS, mAP@50, IDF1, MOTA, ID switches). No number without hardware named.
- Re-run any bug a reviewer claims before "fixing" it.

### Do not
- Commit weights or compiled models (`*.pt`, `*.onnx`, `*.hef`), datasets, videos, or `runs/`.
- Change shared interfaces in `src/primesol/types.py` without a DECISIONS.md entry and telling the lead.
- Break `scripts/run_tracker.py` on `main`: it is the demo path.
- Add features after feature freeze (45 min before pitch).

### Local assistant config
`CLAUDE.md` and `GEMINI.md` only point to this file. Put rules here, not there.

### Shared memory
When you learn something non-obvious (a bug cause, a speed trick, a dataset gotcha, a CTO comment),
**append one dated line to `docs/LEARNINGS.md`** and commit it with your work. Decisions go to `docs/DECISIONS.md`.
