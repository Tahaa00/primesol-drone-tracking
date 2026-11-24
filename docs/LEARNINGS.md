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
- 2026-11-21: synthetic copy-paste frames (1:1 with real) did not raise F1 on held-out real clips (0.946→0.933, 0.749→0.742); they raise recall but cost precision. Use the generator as a stress test, not as training data, until blur/sharpness match better. (synth night run)
- 2026-11-21: Codex gpt-6.2-sol (medium/high) built 6 synth modules in 5-16 min, 73k-135k tokens each, tests passed first run (3-28 tests per module); its review run found 2 real bugs in path3d (pass-behind misses target, 1080p scan 8-9 s). Details: docs/ai-workflow-evolve-2026-11-21.md.
- 2026-11-21: every headless `codex exec` shows 11-45 failing PreToolUse hooks and MCP transport errors; a bare "OK" probe costs 9.7k-26k tokens and ~55 s on all 11 models. Fixed overhead, so batch work into fewer, bigger briefs.
- 2026-11-21: Opus did 80 % of main steps; only 2.4 delegations per 100 steps (Sonnet 1.36, Haiku 0.18); 9 of 97 subagents had no `model` and inherited Opus.
- 2026-11-21: 19 tool calls were blocked for Bash commands over ~7,950 chars (13 inside subagents); put long briefs in a file.
- 2026-11-21: demo_v6, demo_scene_v1 and fara_like cut drone crops from the HARD real test clip (practice:hard), so their hard-clip scores are invalid; use the hard-free asset folder synth_assets_foldB (1360 crops, no hard) and mark leaked cells with * in eval/train_value.
- 2026-11-21 (Marc-Antoine): EEVEE can merge consecutive object IDs above 2048 before writing a 32-bit EXR. Split mask IDs across two half-float-safe color channels to preserve named occluders.
- 2026-11-24 (Marc-Antoine): UE 5.8 headless: `-ExecutePythonScript` makes the editor send QUIT_EDITOR a few frames into a Movie Render Queue job; start scripts from `Content/Python/init_unreal.py` instead. `LevelEditorSubsystem.new_level` on an existing path fails with only a log error and MRQ then renders the stale level: use a fresh level name per run and check the return value.
- 2026-11-24 (Marc-Antoine): UE 5.8 MRQ with PNG+EXR writes one multilayer EXR per frame (RGBA in linear sRGB + ActorHitProxyMask00-02 cryptomatte layers) and ignores {render_pass}; sRGB-encoding the RGBA layer matches the PNG (MAE 0.001), so EXR alone is enough. Unkeyed Scale channels of a transform section must be keyed explicitly.
