# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-21 03:20 · Annotated research reading list · Taha (AI: Claude Opus 5.5, Codex, Gemini via agy)
- **What:** added docs/research/ with an annotated paper list (what each paper does, how it helps us) and three research reports on re-ID gaps, a citation snowball and a fact-check of our notes.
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
