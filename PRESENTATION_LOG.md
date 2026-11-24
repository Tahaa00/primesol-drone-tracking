# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-24 03:05 · Colab notebook set for the full generator-tuning run · Marc-Antoine (AI: Claude Opus 5.5)
- **What:** small fixes (1 file): notebook defaults now fetch all 114 Halmstad sequences, run 60 Optuna trials with 8 clips and 1500 crops each, and a short training every 3rd trial (20 full checks).
- **Why it matters:** 20 full checks are the minimum to measure whether the cheap proxy predicts real detector F1; we track and monitor.
- **Proof:** notebook validates with nbformat; Colab run not measured yet.
- **Slide idea:** none until the run finishes.
- **Honest limits:** run time on Colab not measured; the study resumes from Drive if the session drops.

## 2026-11-24 02:50 · Line endings restored · Marc-Antoine (AI: Claude Opus 5.5)
- **What:** small fixes (2 files): LEARNINGS.md and RESULTS.md back to LF line endings after a Windows write turned them into CRLF.
- **Why it matters:** keeps diffs readable for the team (track and monitor).
- **Proof:** `git diff --ignore-all-space` shows only the added lines.
- **Slide idea:** none.

## 2026-11-24 02:40 · Generator self-tuning: first real smoke run + prompt-to-world check · Marc-Antoine (AI: Claude Opus 5.5 lead, Claude Sonnet subagents, Gemini via agy)
- **What:** the Optuna loop ran for real: 12 Halmstad clips (CC0) split 8 tune / 4 holdout, 808 real drone crops, 5 trials + resume to 6 with the 2D generator; fixed a generator crash when no still backgrounds exist; checked prompt-to-3D-world tools as scene sources.
- **Why it matters:** the generator can now be tuned against real drone footage, never touching the holdout clips; we track and monitor.
- **Proof:** ~45 s per trial on CPU (RTX 3050 Ti idle); best trial real-vs-synthetic crop AUROC 0.993 (0.5 = indistinguishable), size KS 0.357; 3 of 6 trials pruned for too few crops; study resumed 5 → 6; `python -m pytest -q` 326 passed, 1 skipped. Research: `docs/research/42-prompt-world-generators.md` (15 corrections to the AI answer).
- **Slide idea:** "the generator learns from real footage": AUROC per trial, start ≈ 1.0, target 0.5.
- **Honest limits:** 5 trials prove the pipeline, not an improvement; AUROC 0.993 means synthetic crops are still easy to tell apart; no full check (training) ran, so the proxy-vs-real-F1 correlation is not measured. Tencent world models are licence-excluded in the EU.

## 2026-11-24 01:30 · DroneSynth: Unreal 5.8 renders labelled drone clips + ML loop for the generator · Marc-Antoine (AI: Claude Opus 5.5 lead, Claude Sonnet subagents, Gemini via agy)
- **What:** `python -m synthue.run <shot.yaml>` builds a seeded Unreal 5.8 forest scene (sun, fog, clouds, drones, birds) headless, renders it, and writes the same clip layout as synth3d (clip.mp4, MOT gt.txt, YOLO, visibility.csv) with boxes from Unreal's object-ID pass; plus the 3-part ML loop (real Halmstad/DUT bench with tune/holdout split, per-object failure bins → adaptive presets, Optuna search over realism knobs with a cheap real-vs-synthetic proxy) and a Colab notebook to run it.
- **Why it matters:** more varied, exactly labelled training clips for the drone detector and tracker, and the generator tunes itself against real footage instead of guesses; we track and monitor.
- **Proof:** crossing.yaml, 30 frames 640x360: 50–58 s per clip on an RTX 3050 Ti Laptop GPU, 60 GT boxes from the ID pass, two drones cross and get occluded by a trunk; `python -m pytest -q` 325 passed, 1 skipped. Optuna smoke run and Colab run: not measured yet.
- **Slide idea:** strip.jpg of the Unreal crossing shot with ID-pass boxes next to the loop diagram (real bench → failure bins → generator → retrain).
- **Honest limits:** drones are primitive shapes; proxy-vs-real-F1 correlation not measured (needs ~20 full checks); 1080p render time not measured; BoT-SORT path in run_pipeline untested.

## 2026-11-21 21:15 · Three tracker test shots written as editable files · Marc-Antoine (AI: Claude Sonnet 5.5)
- **What:** small fixes (3 files): shot YAMLs t04b_cross_perpendicular, t07_pan_shake_return, t05_small_lowcontrast_return for the forest scene, each reproducing one tracker failure.
- **Why it matters:** each clip tests one weak spot (crossing, camera pan + shake with return, tiny low-contrast return) with exact labels; we track and monitor.
- **Proof:** all three parse with the shot schema; rendered clips not measured yet.
- **Slide idea:** none until rendered.
## 2026-11-21 19:45 · Learning noted: mask IDs above 2048 collide · Marc-Antoine (AI: Claude Sonnet 5.5)
- **What:** small fixes (1 file): LEARNINGS line for the object-ID overflow fixed in 272cb48.
- **Why it matters:** the next big scene does not lose drone labels silently (track and monitor).
- **Proof:** not measured (docs only).
- **Slide idea:** none.
## 2026-11-21 19:30 · 3D shots now test rain, fog, lens dirt and rolling shutter · Marc-Antoine (AI: Codex gpt-6.2-sol, Claude Sonnet 5.5 review)
- **What:** shot fields env.rain/fog/wind/clouds now drive the shared weather backend, lens dirt and raindrops and rolling shutter are applied to the frames (boxes re-derived from the warped visible masks), and the object-ID mask no longer collides above 2048 occluders.
- **Why it matters:** the tracker can be tested under weather and camera hazards with labels that stay correct (track and monitor in bad conditions).
- **Proof:** 81+ synth3d tests pass (85 incl. a 3000-occluder float16 round trip); EEVEE smoke with rain 0.6 and fog 0.3: 2 clips, check_labels OK, visible fractions unchanged (house min 0.00, crossing 0.97/1.00); full suite: 273 passed, 1 skipped, 9 warnings in 67.90s (0:01:07).
- **Slide idea:** same shot at rain 0, 0.5, 1 side by side.
- **Honest limits:** rolling-shutter shear is under 0.1 px at our drone speeds, so it is verified by test, not visually; not yet re-rendered on the forest world.
## 2026-11-21 18:25 · Detailed 3D forest world as a fixed base for drone shots · Marc-Antoine (AI: Codex gpt-6.2-sol, Claude Sonnet/Fable/Opus 5.5, Gemini via agy)
- **What:** one Blender 5.2 world, built headless by script: 200 x 200 m Central-European forest (beech, spruce, pine, birch, oak, snags, ferns, bilberry, logs, rocks, hunting stand, hut), 6 ground cameras at 1.6 m, weather presets (noon, overcast, dusk, golden hour, fog, rain) and a manifest with every object's occlusion class (opaque / see-through / ground).
- **Why it matters:** gives repeatable forest scenes where drones hide behind trunks or show through leaf gaps, with exact per-object ID masks, for tracking and monitoring tests and false-alarm checks.
- **Proof:** build 69.7 s, 3153 objects, 22.2 M triangles drawn (1.45 M unique), RGB 1920x1080 16 samples 6.35 s/frame mean over 6 cameras, ID pass ~3.2 s/frame, VRAM peak 2259 MiB (RTX 3050 Ti laptop); crown sky fraction beech 22 %, birch 18-20 %, spruce 23-25 %, pine 37-38 %; 187 tests pass. Sheets: `runs/synth3d/world/forest/contact.jpg`, `env_contact.jpg`.
- **Slide idea:** 6-camera contact sheet next to its ID-mask sheet, then the 6 weather presets.
- **Honest limits:** not yet plugged into `synth3d/shot.py` (no rendered drone clip from this world yet); tree models are one CC0 model per species with jitter; hunting stand is not against open sky; assets (tevy.dev CC0) stay outside git.
## 2026-11-21 17:10 · Directable 3D shots: depth-correct hiding with exact labels · Marc-Antoine (AI: Codex gpt-6.2-sol, Claude Sonnet 5.5 review)
- **What:** `python -m synth3d.shot shots/<name>.yaml` renders a Blender shot (drone crossing in front of another, hidden behind a house, seen through tree leaves) with boxes taken from the visible pixels only; every test factor (drones, birds, env, camera, hazards) is a YAML field with a default and a `--set` override.
- **Why it matters:** the tracker is tested on real occlusion and re-appearance with the same ID, and the team can sweep one variable at a time (track and monitor under controlled conditions).
- **Proof:** 3 clips x 48 frames at 1280x720 EEVEE, 4.0 s/frame average (2.5 s/frame steady); `synth.check_labels` 3/3 OK; visible fraction min/mean: crossing far drone 0.67/0.98, house 0.00/0.45 (hidden frames 10-35, same ID back), tree 0.23/0.78; 250 tests pass.
- **Slide idea:** contact sheet of the three shots with the visible-fraction curve.
- **Honest limits:** stand-in village, not the forest world yet; rain, lens dirt, rolling shutter, fog and wind are stubs; the clip name in conditions.json is the output folder name; no real drone photos, flat PBR drone materials.
## 2026-11-21 21:00 · One recipe sheet drives still pictures and training videos · Marc-Antoine (AI: Claude Sonnet 5.5 + Codex gpt-6.2-sol tests + Claude Opus review)
- **What:** a CSV row (environment, drones, size, path, hazards, seed) now makes 12 still pictures with labels, a scored contact sheet next to 12 real frames, and the same row also makes 2d or 3d training clips (`synth/stills.py`, `synth/recipe.py`).
- **Why it matters:** the team can change one cell, see in seconds how close the synthetic data is to the real clips, then render videos from the same row; `recipe.json` records row and seed for every clip (tracking and monitoring data we can reproduce).
- **Proof:** 36 pictures in 109 s wall on 8 workers (3.0 s/picture while other jobs used the CPU; 1.1 s/picture measured earlier on a quiet PC; 4.2-9.6 CPU-s/picture). Scores vs real frames: base_forest 68.5, city_busy 65.8, dusk_far 49.7. 209 tests pass. A 2-clip 2d video run from base_forest worked (`base_forest_s1_0000`, `_0001`).
- **Slide idea:** contact sheet synthetic vs real for one row, with the score table.
- **Honest limits:** target of 1 s/picture is missed (path planning alone is about 2.7 s/picture); forest hide-behind-tree works for only part of the pictures; some pictures keep no label; the 2d video generator has no dusk grade, veil, noise or steered-crossing knob and 3d has few hazards (listed in `recipe.json`); the small-drone row scores low on size because real drones are larger.
## 2026-11-21 19:40 · Fixed the last clip that had a drone planned but never in view · Marc-Antoine (AI: Codex gpt-6.2-sol, Claude Sonnet 5.5 review)
- **What:** each planned drone is now checked with the camera projection (at least 60 frames in view at 30 px or wider); a path that fails is replaced by a straight foreground crossing, with a final per-clip guard.
- **Why it matters:** a clip with no visible drone gives no labels for tracking and monitoring; v3 had 1 of 8 clips like that.
- **Proof:** 163 tests pass (1 new, failed before the fix on the real forest_09 scene); the broken clip re-rendered: 720 gt rows, drones labelled in all 360 frames, width p10/p50/p90 76/76/77 px.
- **Slide idea:** none.
- **Honest limits:** the fallback drone is a uniform ~76 px, so such clips add little size variety; the full 8-clip re-render and grade come in the next entry.
## 2026-11-21 19:00 · Every clip now has drones; half the drones make close, slow passes · Marc-Antoine (AI: Codex gpt-6.2-sol, Claude Sonnet 5.5 review)
- **What:** `compose_scene.py` never plans 0 drones any more (retries other modes and depths, then a safe free path), and a `close_share` knob makes about half the drones short, slow, close passes (2-4 s, 1.5-4 m/s) that end at the frame edge or behind an obstacle.
- **Why it matters:** a clip without a labelled drone is useless for tracking and monitoring, and close passes give realistic drone sizes (real clips: box width p50 79 px).
- **Proof:** 162 tests pass (6 new); 2 smoke clips (seed 4): gt width p10/p50/p90 63/77/119 px vs real 46/79/138; both clips pass check_scene, 0 unexplained hidden frames; the failing clip (overcast_04, seed 100001) now plans 2 drones.
- **Slide idea:** width histogram synthetic vs real before/after.
- **Honest limits:** demo `size_px` narrowed to [74, 86] so small drones (real p10 46 px) are now rarer; smoke clips used edge exits, obstacle endings are covered by a unit test only.
## 2026-11-21 18:10 · Training experiment: does synthetic data help the detector? (and a leak found) · Marc-Antoine (AI: Codex draft, Claude Sonnet 5.5)
- **What:** `eval/train_value.py` trains the same small detector with several synthetic mixes under one budget and scores each on the real medium and hard clips (detector, tracker, F1, IDF1), marking results whose assets came from the test clip.
- **Why it matters:** answers the real question for tracking and monitoring: does synthetic data help? It also caught a leak: three of our synthetic sets cut drone crops from the HARD real clip, so their hard-clip scores were invalid.
- **Proof:** yolo26n, 3 epochs, 1 seed, RTX 3050 Ti 4 GB. Medium: real-only F1 0.913, IDF1 0.65; real + 10 % v6 F1 0.958, IDF1 0.96. Hard (only fair arm, pretrain on leak-free foldB then fine-tune on real): F1 0.776 vs 0.756, IDF1 0.76 vs 0.61. Full suite 156 passed before commit.
- **Slide idea:** bar chart real-only vs +synthetic per clip, leaked arms hatched.
- **Honest limits:** one seed, so gaps of 0.02-0.05 may be noise; recall barely moves; leak-free hard-clip mixes are weaker than the leaked ones.
## 2026-11-21 17:30 · Scene builder: obstacle distances now match the distance map; drone sizes follow the real width spread · Marc-Antoine (AI: Codex, Claude Sonnet 5.5)
- **What:** `scene.py` splits obstacles by depth layer and rescales the distance map to each obstacle's metric distance; `path3d.py` lowers the minimum drone distance to 5 m and draws depth from the real width spread.
- **Why it matters:** consistent distances mean drones are occluded by the right obstacles, and closer drones give bigger, more realistic tracking and monitoring targets.
- **Proof:** distance/map mismatches 57 obstacles in about 25 photos -> 0; 200 sampled paths: width p10/p50/p90 39/62/94 px (90 frames, 1-4 m/s) vs 21/31/55 px (150 frames, 2-8 m/s); full suite 156 passed.
- **Slide idea:** drone width histogram, synthetic vs real (46/79/138 px).
- **Honest limits:** long fast paths still stay small; not yet rendered into clips at the time of this commit.
## 2026-11-21 17:00 · Scene mode: drones fly 3D paths and hide behind real obstacles in rendered clips · Marc-Antoine (AI: Codex drafts, Claude Opus 5.5 integration, Claude Sonnet 5.5 review)
- **What:** the generator has a scene mode that composes background photos with metric obstacles, 3D drone paths and per-pixel occlusion, writes exact labels from the visible part only, and logs hidden intervals; `check_scene` verifies each clip.
- **Why it matters:** we can make "lost behind an obstacle, found again with the same ID" on demand with exact labels, the recovery case in tracking and monitoring.
- **Proof:** 8 clips, 2880 frames, 155.5 ms/frame (4 workers); check_scene 8/8 pass, 4 clips with a planned pass-behind pass; 0 leak frames; box width vs f*w/Z 0.91-1.01; grader projection_consistency 100 on 8/8, occlusion_realism 100 on 7/8 (90 on 1), longest full hide 0.97 s, training_value 61-80; full suite 155 passed.
- **Slide idea:** 3-frame strip: drone in front, hidden behind the obstacle, back with the same ID box.
- **Honest limits:** drone width p50 is 48 px vs 79 px real because path3d's 15 m minimum depth caps size; 1.5 s full-hide limit is not enforced in the compositor; dist_map lookup assumes 1920x1080.
## 2026-11-21 16:35 · Review reproductions kept as regression tests for scene, matte and paths · Marc-Antoine (AI: Codex review, Claude Sonnet 5.5)
- **What:** `tests/test_review_scene.py` keeps the Codex review reproductions (pitch convention, pass-behind crossing, thin-branch speed, matte edge cases) as permanent tests.
- **Why it matters:** the bugs found by the review cannot come back unnoticed before the demo.
- **Proof:** 14 of 14 pass; full suite 153 passed.
- **Slide idea:** none.
- **Honest limits:** the 2 s matte speed test is load-dependent on a busy PC.
## 2026-11-21 16:30 · How we worked with AI today, and what we learned · Marc-Antoine (AI: Claude Opus 5.5 and Sonnet 5.5 session evolve run)
- **What:** a workflow note on delegating work to Claude, Codex and Gemini, plus four new dated lines in `docs/LEARNINGS.md`.
- **Why it matters:** shows the judges how the team worked with AI and where it cost time.
- **Proof:** Codex built 6 modules in 5-16 min each with tests passing first run; Opus did 80 % of main steps with 2.4 delegations per 100 steps; 19 tool calls blocked by over-long commands (from the session logs).
- **Slide idea:** "AI workflow" slide with the three tools and their jobs.
- **Honest limits:** numbers come from session logs, not re-measured here.
## 2026-11-21 16:20 · Research: open-source assets and videos we can reuse · Marc-Antoine (AI: Gemini via agy drafts, Claude Sonnet 5.5 check)
- **What:** two notes listing open-source code, 3D drone models, datasets and videos that could replace work we would otherwise build, with licence per item.
- **Why it matters:** saves hackathon time and keeps the track-and-monitor demo legally clean.
- **Proof:** docs only, not measured; 0 local paths, 0 banned words; 62 items still marked UNVERIFIED in the notes.
- **Slide idea:** table "reuse vs build" with licences.
- **Honest limits:** licences and numbers marked UNVERIFIED must be read at the source before use; the draft checks here were light.
## 2026-11-21 16:10 · Scene builder: every background photo gets obstacles with metric distance · Marc-Antoine (AI: Codex gpt-6.2-sol draft, Claude Sonnet 5.5 review, Haiku visual checks)
- **What:** `synth/scene.py` splits each background photo into obstacles (trees, buildings, hills) with distance in metres, plus hand hints per photo set, so drones can fly behind them.
- **Why it matters:** exact "hidden behind obstacle X from frame A to B" labels for the recovery case in tracking and monitoring.
- **Proof:** 35 scenes built, validation table in the dev notes; full suite 153 passed (70 s) incl. scene tests; pitch sign bug in ground distance fixed.
- **Slide idea:** annotated photo "tree 3 · 42 m · 14 m tall".
- **Honest limits:** many scenes still list problems (e.g. one tree split into 12 regions, far ridges at implausible distances, unmasked foliage); distances are estimates, not measured.
## 2026-11-21 15:45 · Sharp sky-vs-obstacle matte for drones hiding behind trees · Marc-Antoine (AI: Claude Fable fix subagent, Codex review)
- **What:** `synth/matte.py` computes a pixel-sharp obstacle-vs-sky alpha from the photo itself, so a drone passes behind a twig but stays visible in the open sky next to it; 5 review bugs fixed (tiny photos, zero horizon, integer sky masks, speed).
- **Why it matters:** soft depth blobs made drones vanish too early; clean occlusion edges give honest "hidden then found again" labels for tracking and monitoring.
- **Proof:** 1920x1080 matte 0.63-0.81 s (was 1.5-2.8 s); output identical to old on test scenes (mean |d| 0.00001, IoU vs ground truth 0.9947); 21 matte/review tests pass.
- **Slide idea:** photo with red obstacle overlay, twigs as partial alpha.
- **Honest limits:** not compared on a real photo; the 2 s speed test is load-dependent when the PC is busy.
## 2026-11-21 15:30 · Pass-behind paths now really cross the chosen tree, and fail fast when impossible · Marc-Antoine (AI: Claude Fable fix subagent, Codex review)
- **What:** two more Codex-confirmed `path3d` bugs fixed: a "hide behind this obstacle" path could miss that obstacle in every frame, and rejecting thin branches at 1080p took 8-9 s.
- **Why it matters:** the "lost behind an obstacle, found again" case must truly involve the obstacle named in the labels, or tracking and monitoring scores are measured on the wrong event.
- **Proof:** review repro now within the 2 s budget (was 8-9 s); 14 of 14 review tests and all path tests pass; both new regression tests fail on the old code.
- **Slide idea:** before/after path crossing a thin tree.
- **Honest limits:** 1 px wide targets are rejected rather than crossed.
## 2026-11-21 15:20 · Clip grader now scores occlusion realism and projection consistency · Marc-Antoine (AI: Codex draft, Claude Sonnet review)
- **What:** `grade_clips.py` gets an occlusion-realism sub-score (weight 0.10) and a projection-consistency diagnostic (100 at 10 % box-width error or less); both stay blank when scene metadata is missing.
- **Why it matters:** judges can see that hiding behind obstacles and drone size vs distance are checked, not just looks, for tracking and monitoring.
- **Proof:** 18 grader tests pass; full suite 135 passed (153 s) before the commit; old grades unchanged without metadata (weights renormalise).
- **Slide idea:** grade table with the two new columns and their reason sentences.
- **Honest limits:** focal length is fixed at 1663 px for 1920 px width; no real-clip calibration of the new score yet.
## 2026-11-21 15:00 · Procedural 3D drone models and a Blender test scene with exact labels · Marc-Antoine (AI: Codex drafts, Claude Fable review subagent, Blender 5.2)
- **What:** `synth3d/` builds three drone models (Mavic-style, FPV X-frame, hexacopter) from code, renders turntables, and renders a short test clip with pixel-exact boxes for tracking and monitoring.
- **Why it matters:** real-looking drones from any angle with perfect labels, without scraping licensed assets (models are our own, CC0).
- **Proof:** turntable review: all three read as multirotors (4/4/6 rotors); smoke run exit 0, 5.9 s/frame for 2 frames, 4 gt rows; two crash bugs fixed (empty-frame strip, start frame above range).
- **Slide idea:** 8-view turntable of the quadcopter next to a rendered clip frame with its box.
- **Honest limits:** drones are tiny in the clip (about 8x3 to 17x7 px) and box size jitters between frames; propellers are static; no automated tests for synth3d.
## 2026-11-21 14:40 · Non-drone distractors (birds, planes, insects, balloons) in synthetic clips · Marc-Antoine (AI: Claude Sonnet 5.5, Codex draft, Claude Fable review subagent)
- **What:** `synth/distractors.py` adds five kinds of unlabelled look-alikes flying in the same 3D scene, so the detector learns what is not a drone.
- **Why it matters:** false alarms are what hurt a track-and-monitor system; training against look-alikes targets exactly the precision drop we saw.
- **Proof:** 32 tests pass (17 before review); mix over 4,000 draws bird 47.5 %, insect 19.1 %, debris 16.5 %, aircraft 14.1 %, balloon/kite 2.8 %; bird size 12-41 px; same seed gives identical frames; review fixed mirrored drawing behind the camera.
- **Slide idea:** frame with a labelled drone and a bird next to it, only the drone boxed.
- **Honest limits:** insects move ~4,500 px/s (median) at 1080p, which looks like flicker, not a trackable object; not yet used by the generator; effect on precision not measured.
## 2026-11-21 14:30 · Drones now fly smooth 3D paths and hide behind trees on purpose · Marc-Antoine (AI: Claude Sonnet 5.5, Claude Fable fix subagent, Codex review)
- **What:** `synth/path3d.py` plans drone flights in metres (free, leave-and-return, pass behind an obstacle) with one camera model; an independent Codex review found 3 bugs, fixed here.
- **Why it matters:** "lost behind a tree, found again with the same ID" can now be made on demand with exact labels, the recovery case fara scores when it tracks and monitors.
- **Proof:** 16 path tests pass (11 existing + 5 new); a 1920x1080 impossible-hide request is rejected in 0.5-0.6 s (was 19.5 s); constant speed now exact at low fps (was 4.946 vs 5 m/s); wide trees crossed one branch at a time.
- **Slide idea:** top-down X-Z map with the drone path passing behind a tree.
- **Honest limits:** `scene.py` has a pitch-sign bug in its ground distance (row 900 reprojects to 884), reported to its owner, not fixed here; the spec said "pitch positive looks up", corrected to "looks down".
## 2026-11-21 14:00 · Phone-camera look for synthetic clips (noise, blur, shutter, compression) · Marc-Antoine (AI: Claude Sonnet 5.5, Claude Fable review subagent)
- **What:** `synth/camera_fx.py` renders synthetic frames like a phone camera: lens blur, then sensor noise, tone curve, sharpening, rolling shutter and video compression; ranges follow the research notes.
- **Why it matters:** clean CGI frames teach a detector shortcuts; a phone-like look is what the real clips have, so tracking and monitoring transfers better.
- **Proof:** 7 tests pass (was 4); 20,000 parameter draws now inside the documented ranges (shutter 1/500-1/2000 s, ISO 50-200, blur sigma 0.8-1.5 px); noise variance within 15 % of the model; found and fixed an integer overflow in motion blur (200 came out as 8) and a noise-before-blur order bug (grain was 2.5-5x too weak).
- **Slide idea:** same frame, clean vs phone-look, with the parameter ranges beside it.
- **Honest limits:** not yet checked against real-clip statistics; uint8 input is read as linear and NaN input is not handled gracefully.
## 2026-11-21 13:30 · Research: why our 1:1 synthetic mix did not help, and the fix recipe · Marc-Antoine (AI: Claude Sonnet 5.5, Gemini via agy draft, fact-checked)
- **What:** a research note over 13 published setups on synthetic data for drone detection and tracking, with a three-arm test plan (5-10 % synthetic mix, synthetic pretrain then real fine-tune, real-only baseline).
- **Why it matters:** published setups only worked with a 5-10 % synthetic share, or with synthetic pretraining followed by real fine-tuning; our 1:1 mix is outside every setup that worked, which explains F1 0.749 -> 0.742 (recall 0.65 -> 0.74, precision 0.90 -> 0.75).
- **Proof:** 13 papers tabled with arXiv IDs; spot check of 1 number against the abstract (Ghiasi 57.3 box AP, matches); the other numbers come from full texts and were not re-checked here (not measured by us).
- **Slide idea:** bar chart of synthetic share per published setup, with our 1:1 mix marked.
- **Honest limits:** none of it is measured on our data; the three arms still have to be run.
## 2026-11-21 13:10 · Scene model spec and research notes for the synthetic generator · Marc-Antoine (AI: Claude Sonnet 5.5, Codex and Gemini drafts)
- **What:** two docs: a spec for per-photo obstacles with metric distance, 3D drone paths and per-pixel occlusion, and research notes on phone-camera realism and simulator/game data.
- **Why it matters:** gives the team one shared definition of "drone hides behind a tree and returns with the same ID", the case fara scores when it tracks and monitors.
- **Proof:** docs only, not measured; checked for local paths and banned wording (0 hits).
- **Slide idea:** top-down X-Z map of camera, obstacles and a drone path.
- **Honest limits:** spec only; the numbers in the research notes are not yet fact-checked against primary sources (UNVERIFIED).
## 2026-11-21 12:45 · Bad drone cut-outs filtered out automatically · Marc-Antoine (AI: Claude Opus 5.5, Claude Fable review subagent)
- **What:** an automatic quality check throws out drone cut-outs with speckles, coloured rims or broken outlines, and a rim key removes leftover background rings; drones get a touch of air haze.
- **Why it matters:** one pasted-looking drone ruins a demo and teaches a detector a shortcut; now the clips look clean without hand-picking.
- **Proof:** 465 of 1536 cut-outs rejected (demo pool 216 -> 175); drone-vs-sky contrast p50 0.85 -> 0.77 (real 0.73); 8 clips `runs/synth/demo_v6`, label check 8/8 OK, 47 tests pass, 96.3 ms/frame.
- **Slide idea:** "rejected vs kept" cut-out grid next to a clean demo frame.
- **Honest limits:** drones now slightly crisper (edge 0.57 vs real 0.46) and large ones rarer (width p90 89 vs 116 px); the filter also shrinks the training presets' cut-out pool.
## 2026-11-21 12:20 · Synthetic drones now as sharp and as big as real ones · Marc-Antoine (AI: Claude Opus 5.5, Claude Fable review subagent)
- **What:** measured 60 real vs 64 synthetic drone crops, found the blur came from an over-eager edge-colour fix, too much motion blur, soft source cut-outs and oversized drones, and fixed all four.
- **Why it matters:** blurry fake drones teach a detector the wrong thing; matching real stats is the minimum before synthetic data can help.
- **Proof:** box width p50 114 -> 75 px (real 73); edge sharpness p50 0.26 -> 0.42 (real 0.46); 8 demo clips `runs/synth/demo_v5`, label check 8/8 OK, 45 tests pass, 91.9 ms/frame.
- **Slide idea:** three rows of crop tiles: real / before / after.
- **Honest limits:** some source cut-outs still carry speckled or green rims (3 of 8 clips); synthetic drones are darker than real (contrast 0.85 vs 0.73); only the demo preset changed.
## 2026-11-21 11:55 · Clip grader reviewed: leak fixed, background check added · Marc-Antoine (AI: Claude Opus 5.5, Claude Fable review subagent)
- **What:** a second AI review of the clip grader fixed 6 bugs (incl. a data leak in the real-clip calibration) and added a "background" sub-score that flags fake-looking backgrounds.
- **Why it matters:** the grader decides which synthetic clips are good enough to show or train on; a leaky grader would have flattered our own clips.
- **Proof:** leak had inflated the real hard clip by 22 points; new background check catches a clip with 6.3 false detections per frame (real clips <= 0.1), now ranked worst of 21; 45 tests pass (grader tests 5 -> 12); 219 s on RTX 3050 Ti.
- **Slide idea:** table "grade before/after review" with the flagged clip and its reason sentence.
- **Honest limits:** blurry or stretched backgrounds are not checked; black-border check has no real failing example; HOG/colour features stand in for DINOv2.
## 2026-11-21 11:31 · Drones now hide behind trees and buildings (per-pixel depth) · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagent; depth maps by Depth Anything V2 Small)
- **What:** each background photo gets a per-pixel depth map (Depth Anything V2 Small, Apache-2.0); the camera moves through it in 8 depth layers, and drones that fly behind a nearer tree or building disappear (soft edge) and come back with the same ID.
- **Why it matters:** "lost behind a tree, found again" is exactly the recovery case fara scores; now we can make it on demand with exact labels.
- **Proof:** 8 demo clips (seed 21), label check 8/8 OK, 7 of 8 clips contain a pass-behind event (e.g. forest_01: drone 2 hidden frames 119–209, returns same ID); 137 ms/frame on the laptop CPU; 45 tests pass.
- **Slide idea:** 3-frame strip: drone in front of the trees → gone → back with the same ID box.
- **Honest limits:** hidden spells can last 3–4 s; drones that hide are small (20–40 px); drones still look softer than real ones; only 2–3 clips checked frame by frame.
## 2026-11-21 10:32 · Work in progress: depth maps for drones hiding behind trees · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagent)
- **What:** `synth/depth.py` loads a per-pixel depth map for each background photo (Depth Anything V2 Small maps, else a height-based guess) so drones can pass behind trees and buildings; generator changes are unfinished.
- **Why it matters:** fara's drones disappear behind trees; our synthetic clips must test that "lost then found again" case.
- **Proof:** 38 tests pass; demo clips not rendered yet (not measured).
- **Slide idea:** none yet.
- **Honest limits:** unfinished, moved to a cloud session; not checked by eye.
## 2026-11-21 10:22 · Clip grader: a score per synthetic clip · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents, research via Gemini checked by the coordinator)
- **What:** `python -m synth.grade_clips` (or START_SYNTH.bat option 5) gives every synthetic clip 7 sub-scores (looks real, clean edges, light match, detector difficulty, motion matches labels, plausible flight, tracker stress), two totals (training value, tracker stress value) and an HTML report with a crop strip and one plain reason per clip, worst first.
- **Why it matters:** we keep only synthetic clips that look like fara's footage and drop broken ones before they mislead training or our tracker tests.
- **Proof:** calibrated on the 3 real practice clips (leave-one-out): real scores 59–100 on looks real, 78–92 clean edges, 82–94 motion, 84–95 flight. Of 21 synthetic clips, the two flagged by eye rank 2nd and 4th worst. 144 s for 24 clips on an RTX 3050 Ti. Tests pass.
- **Slide idea:** report.html screenshot: worst clip on top with "drone looks pasted, detector never finds it".
- **Honest limits:** no DINOv2 (not downloaded), so "looks real" uses hand-made features; a broken background is only caught indirectly; only 3 real clips for calibration; the top-20/bottom-20 training test is not measured.
## 2026-11-21 10:03 · Generator: new landscapes as 2.5D scenes, handheld camera, drones flying nearer/farther · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents)
- **What:** 35 free (CC0) forest/city/mountain/sky/snow photos become moving 2.5D scenes (near ground moves more than far sky), a handheld camera model (drift, jitter, roll, quick pans), drones that fly towards and away from the camera, new presets `moving_camera` and `demo`, and a "Make demo clips" button in START_SYNTH.bat.
- **Why it matters:** fara's test camera may move and the backgrounds will differ from our practice clips; now we can stress the tracker on scenes it has never seen, with exact labels.
- **Proof:** 8 demo clips (12 s, 2–3 drones, forest/city/mountains) pass the label check 8/8; render 47–79 ms/frame on the laptop CPU (3 workers); 29 tests pass. Clips in `runs/synth/demo_v3`.
- **Slide idea:** side-by-side: same drone pair over a city skyline, a forest edge and a mountain, with a shaky camera.
- **Honest limits:** depth is a simple height-based guess, not a real depth model; horizons of the 35 photos were set by hand; some light-coloured cut-outs show a pale halo; not measured yet whether these clips change detector or tracker scores.
## 2026-11-21 07:10 · Second training fold, failure map, realism re-check · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents)
- **What:** trained real-only vs real+synthetic again with the hard clip (a separate recording) held out, ran the same detector+tracker on synthetic clips to get a failure map per condition, and re-ran the realism check.
- **Why it matters:** tells the team where the tracker breaks (fog, dark sky, occlusion) and that synthetic data is a test tool for us, not a free accuracy gain.
- **Proof:** hard clip F1 real only 0.749 vs real+synthetic 0.703 (auto) / 0.742 (N=2); recall 0.65 → 0.74, precision 0.90 → 0.75. Same pipeline: synthetic fara_like F1 0.937 vs real medium 0.946; stress F1 0.308, fog clip 0.006. Real-vs-fake classifier accuracy 0.55 (chance 0.5). yolo26n, RTX 3050 Ti. 24 tests pass.
- **Slide idea:** failure map table (F1 by weather / brightness / occlusion) + "real vs synthetic score the same with the same pipeline".
- **Honest limits:** 2 folds, 1 seed each; stress map has only 6 clips; synthetic drones are still blurrier than real ones.
## 2026-11-21 06:22 · Generator "ready to use" + first real-vs-synthetic training result · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents)
- **What:** double-click `START_SYNTH.bat` (menu: make clips, preview, check labels, build assets), a plain-English `synth/README.md`, a label checker with contact sheet, progress lines and friendly errors; plus the first training test and the ghost-track result.
- **Why it matters:** any teammate can make labelled stress clips in 3 steps; the training test tells us honestly whether synthetic data helps fara's detector.
- **Proof:** yolo26n, 8 epochs, 960 px, RTX 3050 Ti, held-out medium clip: real only F1 0.946 vs real + synthetic 1:1 F1 0.933 (precision 0.92 → 0.95, recall 0.97 → 0.91). Ghost tracks on 11 held-out synthetic clips (simulated detections): IDF1 0.892 vs 0.908 for plain nearest re-association, recovery 62 % vs 75 %. Generator 72 ms/frame wall (3 workers, laptop CPU). 24 tests pass.
- **Slide idea:** "we tested our own idea and it did not help yet" — honest bar chart real vs real+synthetic.
- **Honest limits:** one hold-out clip from the same recording as a training clip; second fold (hard clip held out) still running; ghost test uses simulated, not real, detections.
## 2026-11-21 06:05 · Realism check + ghost-track tracker variant · Marc-Antoine (AI: Claude Opus 5.5, Claude Sonnet subagents)
- **What:** a realism benchmark (real vs synthetic histograms + a real-vs-fake crop classifier) and a "ghost track" re-entry tracker that predicts where a drone that left the picture will come back; the generator now removes real drones by filling from neighbour frames and no longer flickers labels at tree edges.
- **Why it matters:** we only trust synthetic stress tests if they look like fara's footage; ghost tracks target the "recovery after exits" score (20 %).
- **Proof:** 18 fara-like synthetic clips vs 3 real clips: box width KS 0.06 (median 85 vs 79 px), frames with a drone 94 % vs 97 %, contrast KS 0.13. Fine-tuned yolo26n (real only, 8 epochs, 960 px, RTX 3050 Ti) on the held-out medium clip: F1 0.946; IDF1 0.63 without vs 0.94 with the 2-drone cap. 22 tests pass.
- **Slide idea:** histogram overlay real vs synthetic box size; "same pipeline, real and synthetic" diagram.
- **Honest limits:** synthetic drones are still blurrier (median sharpness 165 vs 235) and slower (8.6 vs 12.5 px/frame); the medium clip is cut from the same recording as the easy training clip.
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
