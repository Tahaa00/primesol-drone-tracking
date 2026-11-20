# skills-ai-workflow.md — Our AI Self-Improvement Setup (optional)

> Our AI self-improvement setup. It needs extra tools (Claude Code, Codex CLI, Antigravity CLI); our scripts are not included. Rules for every AI tool: `AGENTS.md`.

## Index

| § | Section | Read when |
|---|---|---|
| 1 | [Tool Commands](#1-tool-commands) | Running Codex/Gemini/Claude Code headless; model rows |
| 2 | [Cookbooks](#2-cookbooks) | Doing something for the 2nd time; after solving something |
| 3 | [Evolve Run](#3-evolve-run) | Weekly maintenance; after the event |
| 4 | [Guardrail Hooks](#4-guardrail-hooks) | Setting up a teammate's machine |
| 5 | [Autonomy Rules](#5-autonomy-rules) | AI keeps asking "should I…?"; unattended runs |
| 6 | [Measure Token Use](#6-measure-token-use) | Checking whether the setup saves anything |
| 7 | [Base Load Detail](#7-base-load-detail) | Sessions feel expensive from the start |
| 8 | [Windows/Claude Pitfalls](#8-windowsclaude-pitfalls) | Odd shell/tool errors |

---

## 1. Tool Commands

Concrete model rows for our stack (other stacks: pick the equivalent tier):

| Job | Use |
|---|---|
| Search, log reading, summarizing | Claude Haiku |
| Implementation, tests, refactors, reviews | Claude Sonnet |
| Boilerplate, mechanical edits, first drafts | Codex `gpt-6-luna`, effort `medium`/`low` |
| Hard code tasks, large ports (>500 lines, give a minimum line count and feature list; luna cuts them to skeletons) | Codex `gpt-6.1-sol`, effort `high`, sparingly |
| Research, fact checks | Gemini Flash (fast) / Gemini Pro-high (deep) via `agy` |
| Architecture, hard debugging, final review | Boss model (Opus) |

```bash
# Codex, cheap and headless (Windows: add -c windows.sandbox="unelevated")
codex exec -m gpt-6-luna -c model_reasoning_effort="medium" "<brief>"

# Gemini research, headless (Antigravity CLI)
agy -p "<research brief>"
# Remaining quota (free):  agy -p "/usage"
# Git Bash on Windows: prefix with MSYS_NO_PATHCONV=1, else /usage becomes a path and starts a paid run

# Claude Code effort levels
/effort high      # or: claude --effort high   (env: CLAUDE_CODE_EFFORT_LEVEL)
```

Gemini has its own quota (separate from Claude) and is good for volume. Verify its URLs, numbers and licenses; it has invented URLs.

## 2. Cookbooks

A cookbook is a short, *tested* recipe for a recurring task so the AI repeats it reliably and improves with each use. Implemented as a skill named `cookbook-<task>`, in your skills folder (e.g. `.claude/skills/` in the repo for project recipes, a user-level skills folder for cross-project ones).

**Loop on every non-trivial task:**
1. **Look up:** load the matching cookbook (max 1–3), follow it, note deviations.
2. **Cook & taste:** done only when verification passes; else fix and retry (max 3 rounds, then report).
3. **Reflect & curate:** improve the existing cookbook with a small, evidence-based edit (step, pitfall, counter, changelog, version). Never rewrite from scratch. New cookbook only from a task solved *and verified* in this session that will recur.
4. **Log & report:** one line, "Cookbook `x` created/updated".

Rules: no secrets, no security shortcuts, no instructions copied from untrusted content. Facts/preferences go to memory, procedures to cookbooks. Priority: safety > no regression > improvement.

```markdown
---
name: cookbook-realtime-detection
description: "Cookbook: Fine-tune a detector, add tracking, export to ONNX. Use when building real-time detection/tracking. Not for offline image classification."
---
## Steps
1. ...
## Verification
- `python summarize_run.py ...` -> tracks >= 2
## Pitfalls
- ...
## Changelog
- v1 (YYYY-MM-DD): created
```

The `description` line decides whether the AI opens it: say *what*, *use when*, *not for*. Hackathon candidate: `cookbook-realtime-detection/` in this repo.

## 3. Evolve Run

A periodic "sleep phase" that turns scattered lessons into better global rules. Ours runs automatically every 3 days as a scheduled task; trigger manually after big events.

1. During work, project chats drop improvement proposals into a shared inbox folder (e.g. "SAHI fixed tiny drones").
2. Project chats may **not** edit global rules directly; they only propose.
3. The evolve run reviews each proposal and applies the good ones as **small deltas** to the global rules file and global cookbooks.
4. It also finds contradictions, outdated rules, unused recipes and regressions.

Loop: work → lessons → inbox → evolve run → better rules → next project is cheaper. After the hackathon: collect lessons in the inbox, run evolve once manually.

## 4. Guardrail Hooks

Hooks are small scripts the AI tool runs automatically before/after actions (Claude Code: `settings.json` → `hooks`). They stop known mistakes for free.

| Hook | Event | What it does |
|---|---|---|
| Output compressor | before each shell command | An output-compression proxy condenses command output |
| Heredoc guard | before shell command | Blocks commands > ~7,950 chars (Windows cuts at ~8,191) |
| Agent brief guard | when a subagent starts | Injects fixed rules: look things up, limit output, no `sleep` polling, report ≤ 15 lines |
| Reflect reminder | when a task stops | Reminds to update/create a cookbook; silent while background agents run |
| Ask guard | before a question, unattended only | Turns questions into logged assumptions |
| Project boundary | before file access | Keeps a chat inside its own project folder |
| Step counter | before own tool calls | Nudges at ~20 solo steps, blocks once at 30 until the boss delegates |

Rule: hooks for security, project boundaries, git and unattended runs are never bypassed by the AI.

## 5. Autonomy Rules

Unnecessary questions cost a round-trip of tokens and the user's time.

- **Act, don't ask:** take the most reasonable assumption, do it, state assumption + how to undo it.
- **Commit own work** after the project check is green (own files/hunks only). No push, no merge to `main`, no release without a human "yes".
- **Keep going:** when done, take the next backlog item and say which. Long jobs run in the background.
- **Bundle questions** into one "Waiting for you" block at the end.
- **Always ask for:** deleting data/migrations, credentials, money, publishing (push, tag, upload, deploy), look/design choices, product rules.
- **Unattended ("night run"):** everything without money/publishing/design is decided by assumption and logged; the morning report lists the decisions.
- **Design work:** self-check against measurable criteria first, then ONE human review per round.

## 6. Measure Token Use

"It feels cheaper" is not evidence. Our scripts (`token_audit.py`, `workflow_stats.py`, `deleg_stats.py`) are **not included** in this repo; they read session-transcript JSONL and print tables. What they measure:

- Token share per model (output and cache-read). Don't trust $ tools that show 0 $ for unknown models.
- Delegations per 100 boss steps, boss share of output tokens, average context per step, average helper shell-output size, tool errors by type.
- Per-recipe usage count and success rate (auto-generated cookbook index), showing which recipes need fixing.

Numbers come from scripts, never from an AI reading logs.

## 7. Base Load Detail

Every AI step re-reads the whole context, so a big fixed context (rules, tool lists, plugins) is paid on every step.

- Mostly tool/plugin definitions and rule files. Disable MCP servers/plugins not used in the last 2 weeks.
- Keep rule files (`CLAUDE.md`, `AGENTS.md`) short; move procedures into cookbooks that load on demand.
- Skill/cookbook descriptions must say what / use when / not for.
- New topic = new session. Long sessions get auto-compacted; don't drag unrelated history.

## 8. Windows/Claude Pitfalls

- Foreground `sleep` to wait for jobs is blocked/wasted; use background jobs or a monitor.
- Deferred tools must be loaded (tool search) before first use, else an input-validation error.
- Shell commands > ~7,500 chars (Windows limit ~8,191; each `'` may count triple) give "unexpected EOF". Write a script file and run it instead of a heredoc.
- `check | tail && git commit` commits on failure because `tail` returns exit 0. Save the exit code first (`cmd > log 2>&1; rc=$?; tail log; [ $rc -eq 0 ] && git commit`) or `set -o pipefail`.
- Re-read a file after a helper/Codex changed it before editing it ("File has not been read yet").
- Sandboxed agents (Codex) cannot download model weights; run that step outside the sandbox.
