# AGENTS.md: rules every coding assistant and teammate follows

Team PrimeSol (Taha, Waleed, Marc-Antoine, Almoez). CF Hackathon 20–22 Nov 2026, Fara challenge:
real-time drone detection + tracking with **stable IDs** (fast motion, close passes, leave/re-enter frame).
**Goal: win.** A stable live demo with hard numbers beats extra features.

## Read first, every session
1. `git pull`
2. `docs/STATUS.md` (who is doing what), `docs/LEARNINGS.md`, `docs/DECISIONS.md`
3. Your task file in `tasks/`

## Stack
- Python 3.11, Ultralytics YOLO11n/s (fine-tuned on drone data) → `src/primesol/detect.py`
- Tracking: BoT-SORT / ByteTrack via Ultralytics trackers, configs in `configs/` → `src/primesol/track.py`
- Re-ID gallery for re-entry → `src/primesol/reid.py`
- Export: ONNX / TensorRT FP16 for speed
- Training: Colab (`notebooks/finetune_colab.ipynb`), weights never committed

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_tracker.py --source path/to/video.mp4 --weights weights/best.pt --tracker configs/botsort_drone.yaml --show
python scripts/eval_mot.py --gt data/gt/seq1.txt --pred runs/pred/seq1.txt
```

## Workflow
- Claim a task in `docs/STATUS.md` **before** starting. Never two people/agents on the same files.
- One branch per task: `task/<name>`, ideally in its own worktree `../wt-<name>`.
- Only touch the files your task file lists. Need another file? Note it in STATUS.md and ask the lead.
- Open a PR into `main`. **Only the lead merges.** No direct pushes to `main` except docs/STATUS.md updates.
- Before committing in a cloud session: set git author (`git config user.name/user.email`).
- Commit messages, PRs and files never name the tool that wrote them: no co-author or "generated with" trailers.
- Every measured result goes into `docs/RESULTS.md` (run, hardware, end-to-end FPS, mAP@50, IDF1, MOTA, ID switches). No number without hardware named.
- Re-run any bug a reviewer claims before "fixing" it.

## Do not
- Commit weights (`*.pt`, `*.onnx`, `*.engine`), datasets, videos, or `runs/`.
- Change shared interfaces in `src/primesol/types.py` without a DECISIONS.md entry and telling the lead.
- Break `scripts/run_tracker.py` on `main`: it is the demo path.
- Add features after feature freeze (45 min before pitch).

## Local assistant config
Assistant-specific config files that just point to this file are kept local (add them to `.git/info/exclude`, not `.gitignore`). Never commit them.

## Shared memory
When you learn something non-obvious (a bug cause, a speed trick, a dataset gotcha, a CTO comment),
**append one dated line to `docs/LEARNINGS.md`** and commit it with your work. Decisions go to `docs/DECISIONS.md`.
