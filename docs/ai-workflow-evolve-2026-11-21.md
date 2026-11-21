# AI workflow evolve run, 2026-11-21

Scope: this project only, Claude Code transcripts of the last 2 days (28 sessions, 123 JSONL files incl. subagents, 3 worktrees), git log of all branches, and 7 Codex runs of the synth-generator session. Numbers come from small Python scripts (`retro_stats.py`, plus ad-hoc counters over the same JSONL), not from model counts.

## Limits of the data
- ccusage and `retro_stats.py` do not filter by date: the $ and error totals cover all transcripts still on disk (23 sessions); the delegation, wait and error-type splits use only files modified in the last 2 days.
- Codex duration is file time or the first/last log timestamp (minutes, approximate). Exit codes were not logged (output went to `.out` files); success below = final message plus the test line in the log.
- Redo rate of Codex output is only visible through edits: the coordinating session made 0 Edit/Write calls on Codex-owned `.py` files. Whether other sessions patched them later is not measured.
- Wait times include nights and breaks.

## Findings (measured)
| Metric | Value | Source |
|---|---|---|
| Main-session assistant steps | 4,990 (Opus 4,013 = 80 %, Sonnet 683, Fable 293) | transcript count |
| Delegations per 100 main steps | 2.4 total: Sonnet 1.36, agy 0.30, Haiku 0.18, inherit-model 0.18, Fable 0.16, Opus 0.06, Codex >= 0.16 (7 runs, one session only) | Agent/Bash tool calls |
| Subagent calls | 97 (68 Sonnet, 9 Haiku, 9 inherit, 8 Fable, 3 Opus) | Agent tool `model` |
| Token share (ccusage) | Opus 62 %, Sonnet 27 %, Fable 10 %, Haiku 1 % | ccusage (no $ for 5.5 models) |
| Cost | $134.80 on Opus, 23 sessions | ccusage |
| Tool errors | 162 (Bash 103, PowerShell 23, Edit 4, rest 32); by kind in the 2-day split: nonzero exit 91, other 32, PreToolUse hook block 19 (13 in subagents), denied 13, edit-not-found 4 | `retro_stats.py`, ad-hoc split |
| Hook blocks, long Bash/heredoc | 24 `err_hook_block` hits, several "~12,000-27,000 chars, limit ~7,950" | `retro_stats.py` |
| Git | 71 non-merge commits, 8 merges, 1 fix-style subject, fix-on-fix 0 % | `retro_stats.py` |
| Files edited >= 3 times | START.bat 30, IDEAS.md 15, README.md 11, COORDINATOR.md 9, autolabel.py 6, finetune.py / two_track.py / run.py 4 each (names merged across worktrees) | Edit/Write count |
| User waiting | 391 user turns, median reply gap 80 s, p90 1,183 s, 88 gaps > 5 min, 22 > 1 h | timestamps |

## Codex runs (synth-generator session; flags `-c windows.sandbox="unelevated" -s workspace-write --skip-git-repo-check`)
| Task | Model / effort | Min | Tokens | Result |
|---|---|---|---|---|
| synth/scene.py + tests | gpt-6.2-sol high | ~14 | 134.6k | 3 tests passed, CLI ran on all photos |
| synth/path3d.py tests | gpt-6.2-sol medium | ~8 | 113.6k | 11 passed |
| synth3d/drone_model.py + render | gpt-6.2-sol high | ~16 | 103.8k | 3 drone types rendered; own note: "still look synthetic" |
| synth/distractors.py | gpt-6.2-sol high | ~8 | 91.4k | 28 passed, demo video checked |
| grader extension | gpt-6.2-sol medium | ~5 | 78.7k | 18 passed (Windows tmp-dir workaround) |
| synth/camera_fx.py | gpt-6.2-sol high | ~5 | 73.4k | 4 passed |
| Code review path3d/matte | gpt-6.2-sol high | ~13 | not logged | 2 confirmed bugs with failing tests (pass-behind misses target core; 1080p thin-branch scan 8-9 s vs 2 s limit); final run 2 failed / 42 passed, by design |

Common to all 7: 11-45 `PreToolUse` hook failures and `rmcp ... Transport channel closed` errors per run, a failing `Stop` hook, `git pull` blocked in the worktree. A bare "Reply only: OK" probe costs 9.7k-26k tokens and ~55 s on every model, so startup noise is a fixed overhead per run.

## Codex model map
Catalog from `codex debug models` (CLI 0.167): gpt-6.2-sol, gpt-6.2-astra, gpt-6.1-terra, gpt-6.1-sol, gpt-6-astra, gpt-6-sol, gpt-6-luna, gpt-5.6-sol/terra/luna, plus hidden gpt-reserve and codex-auto-review. All 11 non-review ids answered an `exec` probe at low effort (exit 0; 9.7k-26.0k tokens; gpt-6.2-astra the most, gpt-6-luna and gpt-6-astra the least).
Official description (OpenAI Codex models page, developers.openai.com/codex/models): Sol is the default for coding and everyday work, Astra for the hardest multi-service work, Terra for images, screens and computer use, Luna for simple high-volume jobs with a known good result. Catalog text: 6.2-sol "fast, go-to"; 6.1-sol "previous generation"; luna "fast and affordable for easier tasks". Efforts low to max (sol, astra, terra also ultra).

| Task type here | Model + effort | Why / evidence |
|---|---|---|
| New Python CV module with tests (scene, path, camera_fx, distractors) | gpt-6.2-sol medium; high for geometry or sign conventions | Measured: 6/6 tests passed on first run, 5-16 min, 73k-135k tokens |
| Blender bpy scripts + renders | gpt-6.2-sol high | Measured 1 run (drone_model); the limit was visual realism, not code |
| Grader / metrics extension | gpt-6.2-sol medium | Measured 1 run, 18 passed |
| Tests for existing code | gpt-6-luna medium | Not measured |
| Boilerplate, data scripts, doc drafts | gpt-6-luna low/medium | Not measured |
| Code review with failing tests | gpt-6.2-sol high (astra high for hard geometry) | Measured 1 sol run: 2 real bugs; astra not measured |
| Hardest multi-file bug | gpt-6.2-astra high | Not measured; official guidance |
| Reading screenshots / UI | gpt-6.1-terra | Not measured; official guidance |
| Long ports (> 500 lines) | sol high, demand line count + feature list | Experience from another project, not measured here |

## Top 5 changes to how we delegate
1. Keep the Codex brief pattern (spec section, tests first, stated acceptance command, "do not commit"): 6/6 builds passed. Draft cookbook `cookbook-codex-synth` is ready for the coordinator to place under `.claude/skills/` (this session could not write there).
2. Remove Codex startup noise for headless runs: 11-45 hook failures and MCP transport errors per run, 10k-26k tokens for "OK". Proposal sits in the global inbox; the fix is untested, check with one probe run.
3. Use luna for tests, boilerplate and docs first, sol only for geometry and Blender. All 7 runs went to sol; luna is unmeasured here, so log pass/fail on the next 2 mechanical tasks.
4. Raise delegation from 2.4 to 8+ per 100 steps: Opus does 80 % of main steps; always pass `model` (9 subagents inherited Opus); log reading to Haiku, edits to Sonnet.
5. Stop long Bash heredocs (19 hook blocks, 13 in subagents) and repeat-edit loops (START.bat 30, IDEAS.md 15, README.md 11, COORDINATOR.md 9 edits): write briefs and docs to a file once, edit in one batch; send the 2 confirmed path3d review bugs through a fix pass.

## From earlier weeks, applied here
Source: global cookbook pitfalls and changelogs (codex, agy, sdd), the global evolve log (runs 15-17, Oct 2026) and the inbox, all from other projects; applied to this project's checking and delegating. Only evidence from those files, nothing re-measured here.

| Lesson (earlier weeks) | Applies here as |
|---|---|
| Codex without a working shell reported "done" but was red twice (Oct 4). With `windows.sandbox="unelevated"` Codex runs the acceptance command itself. | Keep the flag; our 6 builds all ran their own pytest. Still run the suite yourself afterwards. |
| In a plan-driven build with green unit tests, a read-only Codex `gpt-6.1-sol` high review on the diff always found more (1 critical to 14 findings; sdd p11, 13 confirmations). | Our `gpt-6.2-sol` high review found 2 real bugs with failing tests: keep one review run after each module batch, with "failing test first" so only real bugs count. |
| Self-rated "medium/good" design work was wrong in 3 rounds (40 weapons, user found 3-6 flaws each; sdd p21). | Drone looks and synthetic realism: measure first (IoU, size table, brightness), then show one overview; Codex's own note "still looks synthetic" counts as a finding. |
| `check | tail -1 && git commit` commits on red (sdd p1, Momentum 2026-10-18). | Save the pytest exit code before committing; pre-commit hook here only checks the log entry, not tests. |
| agy/Gemini Flash invents URLs and API details (10 of 25 URLs wrong after a Flash fallback; agy p7, p29); a telemetry hook can make agy answer from memory with status SUCCESS (p30). | Fact-check every cited repo/licence/URL in docs/research against the source (AGENTS.md already says so); check agy output for "no web search" lines. |
| Subagent shell output averaged 2,355-3,084 chars vs 1,310 for the main session (token audit, Oct 24-26); heredocs over ~7,950 chars are blocked. | Matches 13 of 19 blocks in subagents here: briefs go to files, reports capped at 15 lines. |
| Parallel sessions in one repo caused revert ping-pong when file ownership was unclear (sdd p25). | 28 sessions, 3 worktrees: keep `docs/STATUS.md` claims; check `git status` before dispatching. |
| Global delegation measure: 9.6 delegations per 100 own calls and Opus 0.32-0.40 of tokens incl. subagents (evolve run 15, Oct 24). | This project: 2.4 per 100 main steps and 62% Opus tokens, so well below the global level. Target 8+. |

Wasted or unproven: luna and astra have no run here yet, and the old pitfall "Codex without shell" (p8) is superseded by the `unelevated` flag. A separate review model on top of script-derived numbers added nothing, so the numbers above were self-checked against the raw script output in one pass (no extra check agent).
