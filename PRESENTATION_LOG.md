# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-20 22:00 · Common team rules, presentation log and commit check · Marc-Antoine (AI: Claude Opus 5.5)
- **What:** shared AI rules, a commit hook and a GitHub check that make every commit add a log entry, a PR template, the AI workflow doc and a cookbook skill.
- **Why it matters:** any new team project can start with the same rules and the same evidence trail in one copy.
- **Proof:** hook test: a commit without a log change was refused (exit 1).
- **Slide idea:** "Our AI rules travel with us: one repo, one hook, one log."
- **Honest limits:** the hook only runs after `git config core.hooksPath .githooks`; no code changed.
