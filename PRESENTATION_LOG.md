# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-21 05:45 · Synthetic drone video generator + one eval pipeline · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents, Gemini via agy)
- **What:** a 2D copy-paste generator that pastes real drone cut-outs onto real dusk background clips (real drones removed by filling from neighbour frames) with 3D-like motion, exits with same-ID return, crossings, blur, shake, weather, birds; plus one pipeline video → detector → tracker → fara txt → score that runs on real and synthetic clips alike.
- **Why it matters:** we can stress-test track and monitor (ID recovery after exits, crossings, 1–10 drones) with exact ground truth, and build a failure map per condition instead of guessing.
- **Proof:** 19 tests pass (`python -m pytest -q`). Stock COCO yolo26n + our tracker on the 3 real practice clips (RTX 3050 Ti laptop, imgsz 1280): F1 0.89 / 0.56 / 0.48 (easy/medium/hard); IDF1 on easy 0.67 without vs 0.89 with the 2-drone cap. Generator ~175 ms/frame per CPU worker.
- **Slide idea:** side-by-side real frame vs synthetic frame, plus the failure-map table.
- **Honest limits:** first realism check (4 early clips): a small CNN still tells synthetic crops from real ones at 0.80 accuracy; tuning in progress. No training gain measured yet.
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
