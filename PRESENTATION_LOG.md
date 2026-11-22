## 2026-11-22 20:24 · Post-hackathon cleanup · Taha (AI: Codex GPT-6.1 Sol, review Claude Opus 5.5)
- **What:** rewrote the final-release guide, added final scores, archived stale write-ups and tasks, and removed unreferenced one-off scripts.
- **Why it matters:** keeps the evidence and commands for how we track and monitor easy to find after the hackathon.
- **Proof:** Apple Silicon CPU: 763 tests passed, 7 skipped; README.md and docs/RESULTS.md.
- **Slide idea:** show practice and independent hidden-video scores beside the final pipeline.
- **Honest limits:** no device run or new performance measurement; recall and re-entry remain the main gap.

## 2026-11-22 02:30 · Live demo app: upload a video, the Pi tracks it · Taha (AI: Gemini via agy, review Claude Opus 5.5)
- **What:** a one-page local web app: upload a video, it is copied to the Raspberry Pi 5 + Hailo-8, run with the active release, and detection.txt, FPS, latency and an annotated video (box + ID per drone) come back on screen.
- **Why it matters:** the judges can hand us any clip and watch us track and monitor it on the edge board in about a minute, with real timing from the Pi.
- **Proof:** indoor test clip (270 frames) through the app on the Pi: 76.1 FPS, latency p50/p95/max 23.4/25.5/34.9 ms, 1 drone ID; 4 app tests + 759 repo tests passed.
- **Slide idea:** live demo: drop a clip, show the stat cards and annotated video side by side with detection.txt.
- **Honest limits:** one run at a time (the Pi lock turns away a second run); the annotated video is drawn on the Mac from detection.txt, not on the Pi.

## 2026-11-22 01:40 · Real time on the Pi: 26 ms per frame at 59 FPS · Taha (AI: Claude Opus 5.5)
- **What:** ran the real-time pipeline with the CNN trust gate on the Raspberry Pi 5 + Hailo-8 and made 2 Hailo requests in flight the real-time default.
- **Why it matters:** every frame is answered from that frame and earlier ones only, 26 ms after it arrives, so we track and monitor live instead of writing answers up to 8.8 s late.
- **Proof:** Pi 5 + Hailo-8, 3 practice clips, 2,599 frames: IDF1 0.896614, MOTA 0.825591, 1 ID switch, 26 false boxes; latency p50/p95/max 26.3/31.2/89.6 ms at 59.2 FPS (old release: p50 42 ms, max 8,826 ms).
- **Slide idea:** latency histogram old vs new, plus the table "0.75 s hold 0.891 vs real time + CNN gate 0.897".
- **Honest limits:** reused practice clips; the Pi hit its soft thermal limit during back-to-back runs; one hard-clip drone return now appears ~2.5 s later than before.

## 2026-11-22 01:00 · Causal CNN trust gate for real-time tracking · Taha (AI: Gemini via agy)
- **What:** added an opt-in causal per-ID CNN trust gate (`--cnn-trust-gate`, `TrustGate`) that verifies new track IDs on `[t-2,t-1,t]` before emitting them in `--realtime on` mode.
- **Why it matters:** lets us track and monitor drones immediately without a 0.75 s hold while dropping false-alarm tracks (pooled FP 113→26, ID switches 3→1).
- **Proof:** Darwin arm64 calibrated Pi-cache replay (2,599 frames): pooled IDF1 0.882213→0.896614 (beats 0.75 s hold 0.891092), MOTA 0.825591, 114 CNN calls, 30 prefix checks and 9 unit checks pass; Pi E2E FPS not measured.
- **Slide idea:** compare realtime no-gate (0.882), delayed 0.75 s hold (0.891), and realtime + CNN trust gate (0.897, 1 ID switch, 26 FP).
- **Honest limits:** reused practice data (prior LOVO 0.896208); Pi end-to-end latency and mAP@50 not measured yet.

## 2026-11-22 00:45 · Each frame gets an immediate answer · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added opt-in causal output that suppresses unconfirmed boxes and flushes each frame immediately.
- **Why it matters:** tracking and monitoring no longer waits for later frames to finalize earlier answers.
- **Proof:** Apple M3 Pro: IDF1 .882213, 30 real-cache prefix checks, 750 tests passed; report .agent/realtime_report.md.
- **Slide idea:** compare delayed .891092 accuracy with immediate .882213 output and show the Pi latency measurement command.
- **Honest limits:** reused practice data; Pi end-to-end latency not measured; failed runs leave a partial result.

## 2026-11-21 22:50 · A short test video still gets a result file · Waleed (AI: Claude Opus 5.5)
- **What:** if a video ends earlier than its header says, the first run now still writes detection.txt for every frame it read (with a warning) instead of stopping with no file; a re-run never replaces an earlier complete result.
- **Why it matters:** on Sunday a missing file scores zero for that clip; phone videos can have approximate frame counts.
- **Proof:** new test cuts a 12-frame video after 4 frames: detection.txt has frames 1-4 with -1 rows and the summary warns; the existing "keep previous result" test still passes; full suite 681 passed / 1 skipped (5 failures identical on main in this runner). Pi run: not measured.
- **Slide idea:** none (robustness detail for Q&A).
- **Honest limits:** the warning is only in the console and the JSON summary; nobody is paged.

## 2026-11-21 · One submission file per video · Tahaa00
- The team can hand in the `detection.txt` beside each video directly. Each frame has its box and ID rows or a timed empty-frame row.
- On Apple Silicon, all three practice replays created exactly one file apiece and ran silently. All 3,310 rows matched the saved Pi results in the first six fields. The full suite passed 685 tests with one optional cache check skipped.
- Show one sequence folder and its result file, including one frame with multiple rows and one empty frame.
- The Pi was offline during this check. The timestamps are from replay.

## 2026-11-21 · Live-test output and per-frame answer latency · Waleed and Tahaa00
- The pipeline reports when each frame’s answer became final, including empty frames and decisions deferred until the video ended.
- One command can also save a six-column copy for tools that use the original box format.
- On Apple Silicon, replay covered 2,599 practice frames. All 3,062 boxes and IDs matched the saved Raspberry Pi results. The integrated suite passed 686 tests with one optional cache check skipped.
- Slide idea: show an empty frame and a late-confirmed detection beside their receipt and answer times.

## 2026-11-21 · Recovering an ID at the image border · Tahaa00
- A drone returning partly outside the right edge regained ID 2 across 29 measured boxes.
- On three practice clips the same-ID return count rose from 6/11 to 7/11, with no additional missed or extra boxes. The candidate runs in offline cache replay.
- Full test suite on the main-based branch: 675 passed, 1 skipped.
- A before/after clip at frame 436 shows the same box labeled ID 3 and ID 2.

## 2026-11-21 21:55 · Every video frame has a timed result · Tahaa00
- **What** — Each frame gets its receipt and final answer times in the organisers’ new `detection.txt`, including frames with no drones.
- **Why it matters** — The judges can measure how long a decision took, including time spent confirming a track.
- **Proof** — On Apple Silicon, replay of 2,599 practice frames reproduced all 3,062 archived Pi boxes and IDs and recorded 248 empty frames. The standard suite passed 665 tests with one optional cache test skipped.
- **Slide idea** — Show a frame with two boxes beside its two rows, followed by an empty frame with its timing row.

## 2026-11-21 21:33 · Headless Pi pipeline, videos drawn from the output · Almoez (AI: Claude Opus 5.5)
- **What:** removed the pipeline's built-in demo video; a separate script now draws each tracked box on its own frame from the output file.
- **Why it matters:** the Pi does only what is scored (track and monitor → six-column output), and demo videos can no longer show late boxes on the wrong frame.
- **Proof:** Pi 5 + Hailo-8 medium clip 82.5 FPS, output byte-identical to main (IDF1 0.944, 0 switches, 2 IDs); 640 tests passed; 0.75 s confirmation sweep kept (lower adds false boxes only).
- **Slide idea:** the medium clip video with ID 1 / ID 3 boxes and the frame counter, beside "IDF1 0.944, 0 ID switches, 82.5 FPS on the Pi".
- **Honest limits:** one clip, one timing run; sweep on practice clips used in design.

## 2026-11-21 20:48 · Combo measured on the real Pi · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** paired Pi runs of bridge-only vs combo (bridge + velocity evidence + 0.75 s output support).
- **Why it matters:** the accuracy gain holds on the actual edge hardware at full speed.
- **Proof:** Pi 5 + Hailo-8 pooled IDF1 0.872→0.891, MOTA 0.805→0.825, switches 5→3, 77.6 FPS; Pi MOTs byte-identical to Mac replay.
- **Slide idea:** 0.810 → 0.872 → 0.891 staircase with FPS held at ~77.
- **Honest limits:** reused practice clips; LOVO 0.881; one timing pair.

## 2026-11-21 20:38 · Combined identity improvements · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** preserved both tracking options through the merge and exposed them in the pipeline with defaults off.
- **Why it matters:** track and monitor fast drones with fewer identity changes and short false alarms.
- **Proof:** Apple M3 Pro calibrated-cache pooled IDF1 .872192→.891092, switches5→3, returns6/11 unchanged;644 tests passed,7 skipped;28 byte checks.
- **Slide idea:** compare three clips and show pooled accuracy beside held-out selection results.
- **Honest limits:** reused practice; LOVO IDF1 .880974; short true sightings may be suppressed; no new Pi timing.

## 2026-11-21 20:30 · Preserve IDs during fast flight · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an optional measured-speed rule and diagnosed every easy identity switch and fragment.
- **Why it matters:** track and monitor fast drones with fewer false identity changes.
- **Proof:** Darwin arm64 CPU cache replay: easy IDF1 .890714→.933165, pooled switches5→3;625 tests passed/7 skipped.
- **Slide idea:** show frames203/206 and240/243 with the old and retained IDs.
- **Honest limits:** border return still fails; conservative LOVO gains nothing, so default stays OFF; Pi cost unmeasured.
## 2026-11-21 20:34 · Suppressed short clutter identities · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added optional measured-output confirmation that buffers early boxes and releases them only for sustained identities.
- **Why it matters:** track and monitor with fewer false alarms while preserving measured drone coverage.
- **Proof:** Apple M3 Pro replay of Pi5/Hailo8 caches:67 unmatched boxes removed, pooled IDF1 .872192→.880974;625 tests passed,7 skipped;14 default-output byte checks.
- **Slide idea:** show hard short clutter tracks disappearing beside unchanged drone tracks and pooled accuracy.
- **Honest limits:** initial output delay; brief real sightings may disappear; reused clips, no new Pi validation.
## 2026-11-21 20:30 · Range fix measured on Pi · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** tested the recompiled detector and selected calibrated run1 for a new flight capture.
- **Why it matters:** measured stable-ID tracking and preserved the Pi's own evidence output.
- **Proof:** Pi5/Hailo8 range01 IDF1 .407956, 0/11 returns; calibrated run1 .809999, 6/11; Apple M3 Pro 601 tests passed, 7 skipped.
- **Slide idea:** compare confidence and practice ID scores, then show the new-flight raw output checksum.
- **Honest limits:** practice clips are tuned on; new flight has no GT; range-only fix did not recover confidence.

## 2026-11-21 20:23 · Verified optional recovery on hardware · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added the optional motion bridge pipeline flag and measured paired real Pi runs.
- **Why it matters:** track and monitor fast drones with hardware-verified identity continuity and speed.
- **Proof:** Pi5/Hailo8 pooled IDF1 .810→.872, switches6→5, OFF/ON78.020/76.913FPS; Apple M3 Pro616 tests passed,7 skipped; .agent/report2.md.
- **Slide idea:** show medium identity recovery beside matching Mac/Pi output hashes and live FPS.
- **Honest limits:** reused clips, one pair per clip; historical uncalibrated reference differs; default OFF.

## 2026-11-21 20:18 · Fast-gap identity recovery · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** diagnosed a fast drone taking an old clutter ID and added optional short-gap motion recovery.
- **Why it matters:** track and monitor the same drone across missed detections with less identity confusion.
- **Proof:** Darwin arm64 cached Pi5/Hailo8 replay: medium IDF1 .647→.921, pooled .810→.872; 613 tests passed,7 skipped; four extra outputs identical.
- **Slide idea:** show frame366→388, the rejected correct ID, and the recovered continuous ID.
- **Honest limits:** reused practice clips; LOVO medium selects baseline, no independent accuracy gain or new Pi timing; default OFF.

## 2026-11-21 19:55 · Make range01 compilation usable from a private repo · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added a Colab notebook that checks an uploaded compiler and re-optimizes run1 from ONNX with the forced class range.
- **Why it matters:** makes the next track and monitor accuracy trial reproducible without private GitHub download failures.
- **Proof:** Apple M3 Pro CPU:8 cells parse,4 log-validation cases checked;601 tests passed,7 skipped.
- **Slide idea:** show verified500 calibration and forced[0,1] log lines beside the saved Drive artifact.
- **Honest limits:** notebook not executed in Colab; new HEF recovery and compile time are not measured.

## 2026-11-21 19:54 · Repair run1 detector confidence without recompiling · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an optional HEF-bound score remap fitted on training calibration images, preserving tracker defaults.
- **Why it matters:** track and monitor with stronger identity evidence while retaining the existing compiled model.
- **Proof:** Apple M3 Pro CPU replay of Pi5/Hailo8 detections: IDF1 .809999, returns6/11; 601 tests passed,7 skipped; actual Pi5/Hailo8 pooled76.263FPS.
- **Slide idea:** compare run1 before/after against historical cal500 and show paired-score calibration.
- **Honest limits:** practice scores are not blind; multiplier is diagnostic only; range01 compile remains separate.

## 2026-11-21 19:41 · Located confidence loss before tracking · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compared matching float and Pi detections, added a class-range compiler safeguard and documented the exact fresh rebuild.
- **Why it matters:** track and monitor needs confidence strong enough to confirm stable IDs; retain the proven cal500 deployment.
- **Proof:** Apple M3 Pro CPU: 599 tests passed, 7 skipped; Pi5/Hailo8: raw F1 .896191, tracking-box F1 .477037; docs/archive/RUN1_HEF_DIAGNOSIS.md.
- **Slide idea:** show nearly identical boxes beside .843 float and .388 native HEF confidence.
- **Honest limits:** no new HEF compiled; compiler mitigation recovery remains unmeasured; practice clips are not blind.

## 2026-11-21 19:28 · Kept hardware evidence reviewable · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** reconciled the benchmark records with the latest main branch while preserving the measured runtime source.
- **Why it matters:** judges can compare track and monitor evidence without confusing later tracker features with this hardware run.
- **Proof:** Darwin arm64 CPU: 598 tests passed, 7 skipped; docs/RESULTS.md.
- **Slide idea:** show the pinned runtime revision beside the paired Pi results.
- **Honest limits:** this documentation reconciliation adds no Pi measurement.

## 2026-11-21 19:26 · Measured run-1 detector on hardware · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compared run-1 with cal500 on the Pi using frozen deployed tracking defaults and exact detection replay.
- **Why it matters:** track and monitor needs reliable observations; cal500 remains the stronger demonstrated detector.
- **Proof:** Raspberry Pi 5 + Hailo-8/4.23: run1 IDF1 .407619,0/11 returns versus cal500 .800330,4/11; Darwin arm64 CPU562 tests passed,7 skipped.
- **Slide idea:** show the paired practice score rows and the eleven failed-return causes in docs/RESULTS.md.
- **Honest limits:** practice clips were tuned on; scores are not blind; hard timing includes a thermal soft limit; mAP not measured.

## 2026-11-21 18:35 · Prepared run1 hardware benchmark · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** prepared a CPU Colab compiler notebook and scored Waleed's saved BoT-SORT outputs.
- **Why it matters:** track and monitor needs stable returning IDs as well as good boxes.
- **Proof:** Darwin arm64 CPU: 0/11 returns, pooled IDF1 .509437, MOTA .806954; 487 tests passed, 7 skipped; notebooks/compile_hailo_334_run1.ipynb.
- **Slide idea:** show saved BoT-SORT return counts beside the planned Pi hardware check.
- **Honest limits:** reused practice clips are not blind; new HEF/Pi speed and accuracy not measured.
## 2026-11-21 19:20 · Kept ID tests compatible with demo updates · Almoez (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** integrated current demo utilities and resolved the shared presentation-log conflict.
- **Why it matters:** the optional tracking improvement can be reviewed alongside the team's current demo.
- **Proof:** AMD EPYC 9V74 CPU: 593 tests passed, four skipped; eight failures also occur on unchanged main (557 passed); tracker and benchmark hashes unchanged.
- **Slide idea:** pair the short-gap comparison with the current demo view.
- **Honest limits:** four Ultralytics imports, three Torch imports and the existing cloud timing check fail in this environment; real cal500/Pi adoption remains pending.

## 2026-11-21 18:58 · Reduced short-gap ID swaps · Almoez (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an optional uncertainty penalty and exact-cache switch diagnostics while preserving the demo settings.
- **Why it matters:** tracking and monitoring can test ID continuity improvements without replacing the proven configuration.
- **Proof:** AMD EPYC 9V74 CPU: fresh synthetic switches754→516, mean IDF1 .764000→.782362; 583 tests passed, six unchanged baseline failures; docs/archive/VISIBLE_ID_RETENTION.md.
- **Slide idea:** show the stationary short-gap swap before and after beside the dense-crossing regressions.
- **Honest limits:** seven fresh cases lose IDF1; real cal500 and Pi checks remain pending; the option stays off.

## 2026-11-21 18:50 · Built the side-by-side demo view · Taha (AI: Antigravity Gemini 4)
- **What:** offline split-screen render of plain YOLO + BoT-SORT vs our ID-recovery pipeline on the same cached detections, with on-screen re-entry/veto reasons and a sky radar where lost drones keep a fading predicted dot and uncertainty circle.
- **Why it matters:** judges see ID stability and the reason behind each re-entry decision instead of a number on a slide.
- **Proof:** Apple M3 Pro CPU, cal500 cache: hard clip baseline IDF1 .485 / 12 ID switches / 39 IDs vs ours .761 / 5 / 5; pooled .482 vs .800; our replay byte-identical to run_pipeline --cache; render 1375 frames in 14 s; 499 tests passed, 7 skipped.
- **Slide idea:** play 10 s of the hard clip split-screen and pause on a re-entry banner.
- **Honest limits:** reused practice clips, not blind; offline render, not live on the Pi; mp4v encoding (no ffmpeg on this Mac).

## 2026-11-21 18:50 · Edge-aware returns validated on the real Pi: same results, same speed · Almoez (AI: Claude Opus 5.5)
- **What:** ran the full pipeline with the new edge-aware tracker on the Raspberry Pi 5 + Hailo-8: three headless repeats per practice clip plus the 720p radar recording.
- **Why it matters:** the live demo now keeps 7 of 11 returning drones on their old ID (was 4), while we track and monitor at unchanged speed.
- **Proof:** Pi 5 + Hailo-8: IDF1 0.817932, MOTA 0.750209, 6 switches (was 0.800330 / 0.749374 / 9); same-ID returns 7/11; 83.17 / 82.50 / 74.15 FPS headless, 36.44 FPS recording; all runs byte-identical to each other and to the Mac replay.
- **Slide idea:** before/after table, "returning drone keeps its ID: 4/11 → 7/11", with the radar clip.
- **Honest limits:** 11 real returns only; the remaining 4 failures are detector misses; the Pi peaked at 78.5 °C.

## 2026-11-21 18:35 · Returning drones keep their ID more often: the tracker remembers the exit edge · Almoez (AI: Claude Opus 5.5)
- **What:** the tracker remembers which image edge a drone left by; a drone coming back through that edge is preferred for the old ID, and boxes cut by that edge get a wider size check.
- **Why it matters:** keeping the same ID after a drone leaves and re-enters is Fara's main ask; we track and monitor each drone as one identity.
- **Proof:** exact Pi cal500 detections replayed on Mac arm64: same-ID returns 4/11 → 7/11, IDF1 0.800330 → 0.817932, switches 9 → 6, IDs unchanged (12); simulations (perfect + 8 noisy seeds) 48/99 → 59/99 same-ID, switches 123 → 111; leave-one-video-out never worse; tracker 0.143 ms/frame. Tests 484 passed (5 fail only without Ultralytics/torch).
- **Slide idea:** "left right, came back right": the hard-video return that now keeps ID 1 instead of picking a ghost ID.
- **Honest limits:** the 4 remaining failed returns are detector misses (drone not detected before leaving or when coming back); only 11 real returns; Pi pipeline validation in the next entry.
## 2026-11-21 18:26 · Combined tracker controls tested · Taha (AI: Codex gpt-6.1-sol)
- **What:** combined three optional identity controls and preserved deployed defaults.
- **Why it matters:** oracle gains alone do not justify changing how we track and monitor real detections.
- **Proof:** Apple M3 Pro CPU, reused practice data, not blind: 545 tests passed, 7 skipped; 36 OFF MOTs match original bytes; combined cal500 IDF1 .699318 vs .800330 OFF.
- **Slide idea:** show perfect-box gains beside real-detector and held-out regressions, with all controls kept OFF.
- **Honest limits:** reused correlated clips, unverified extra-cache checkpoint, no Pi or end-to-end throughput measurement.

## 2026-11-21 18:18 · Optional birth guard scored · Taha (AI: Codex gpt-6.1-sol)
- **What:** Added an opt-in movement guard for new IDs and retroactive reuse of lost IDs during short appearances.
- **Why it matters:** Shows when extra same-ID returns help us track and monitor, and when identity continuity gets worse.
- **Proof:** Apple M3 Pro CPU, reused practice data, not blind: cal500 IDF1 0.800330→0.598214, returns 4/11→6/11; 509 tests passed, 7 skipped; .agent/summary.md.
- **Slide idea:** Show the improved oracle return beside the real-detector regression and the KEEP OFF verdict.
- **Honest limits:** Hovering new drones wait for movement; two held-out folds regress; 1341 still fails the unchanged size gate.

## 2026-11-21 18:14 · Tested optional return size gate · Taha (AI: Codex gpt-6.1-sol)
- **What:** added an optional capped size gate for returning tracks, preserving deployed defaults.
- **Why it matters:** measured whether wider return gates help track and monitor stable identities without changing deployment.
- **Proof:** Apple M3 Pro CPU, reused practice data, not blind: 506 tests passed, seven skipped; 36 OFF MOT files match original bytes; docs/RESULTS.md.
- **Slide idea:** show unchanged cal500 results beside the L0 regression and keep-OFF verdict.
- **Honest limits:** wider gates alone do not repair competing identity history or clipped-box costs; no Pi or blind validation.

## 2026-11-21 18:14 · Continuity tested, default preserved · PrimeSol (AI: Codex gpt-6.1-sol)
- **What:** added one opt-in continuity flag and scored three settings on reused practice data, not blind.
- **Why it matters:** track and monitor with stable IDs; keep the measured deployed choice when oracle gains do not transfer.
- **Proof:** Apple M3 Pro CPU: 513 tests passed; 36 OFF outputs byte-identical; cal500 IDF1 0.800330 OFF vs 0.656391 reference ON.
- **Slide idea:** show perfect-box gains beside real-cache and held-out regressions.
- **Honest limits:** reused practice data, not blind; no Pi or end-to-end timing; feature stays OFF.

## 2026-11-21 18:00 · Measured the perfect-box tracking ceiling · Tahaa00 (AI: Codex gpt-6.1-sol)
- **What:** compared deployed detections with perfect and degraded GT-box detectors without changing tracking behavior.
- **Why it matters:** separates detection gaps from identity-layer limits when we track and monitor returning drones.
- **Proof:** Apple M3 Pro CPU, reused practice data, not blind: L0 IDF1 .867744, 6/11 returns; 493 tests passed, seven skipped; docs/archive/ORACLE_TEST.md.
- **Slide idea:** show the detector-quality ladder and persistent size-gate/short-appearance failures.
- **Honest limits:** synthetic errors on reused practice data, not blind; no end-to-end throughput or mAP measured.

## 2026-11-21 17:33 · Tested targeted return recovery · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** tested three optional recovery rules and smaller appearance crops on cached detections.
- **Why it matters:** tracking and monitoring retains the proven baseline when an extra counted return hides worse identity accuracy.
- **Proof:** Apple M3 Pro CPU: 29 configs; frozen4/11 returns, IDF1 .800330; 112px forward24.892ms; 459 tests passed,6 skipped; docs/archive/REENTRY_APPEARANCE.md.
- **Slide idea:** show the scorer's extra return beside its global IDF1 loss and the retained baseline.
- **Honest limits:** two reused capture groups, no Pi appearance timing; all additions remain opt-in.

## 2026-11-21 17:19 · Tested appearance for returning IDs · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an optional appearance cost and tested retention, hold and gating on cached detections.
- **Why it matters:** tracking and monitoring keeps its proven baseline when extra evidence worsens identity consistency.
- **Proof:** Apple M3 Pro CPU: cal500 baseline IDF1 .800330, 4/11 returns; shorter hold .779643, 5/11; 443 tests passed, six skipped; docs/archive/REENTRY_APPEARANCE.md.
- **Slide idea:** show the extra recovered return beside the lost identity accuracy and rejected adoption gate.
- **Honest limits:** two reused capture groups; no added labelled videos or measured Pi appearance cost; defaults unchanged.

## 2026-11-21 17:16 · Replayed the exact deployed detections · Tahaa00 (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** captured the selected Pi detector inputs and explained every labeled return without training or tuning.
- **Why it matters:** the team can reproduce track-and-monitor identity decisions and distinguish detector failures from identity reuse mistakes.
- **Proof:** Pi 5 + Hailo-8 captured 2,599 frames; Mac arm64 replay matched all three deployed MOT files byte-for-byte; 439 tests passed, eight skipped.
- **Slide idea:** show four successful returns beside the seven failures and their measured gates or competing costs.
- **Honest limits:** reused practice clips; no additional identity-labeled held-out video found; dump memory grows with clip length.

## 2026-11-21 17:15 · Tested whether cloud recovery earns its complexity · Almoez (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** corrected biased old/new identity evidence and added a repeatable cloud comparison.
- **Why it matters:** track and monitor with the configuration that preserves more IDs at lower tracker cost.
- **Proof:** AMD EPYC 9V74 CPU, 2,340 synthetic replays; fresh off/full returns 161/180 vs 153/180; 131 focused tests passed; full suite 451 passed, six failed, three skipped.
- **Slide idea:** compare off, old cloud and corrected cloud; keep cloud off after the measured regression.
- **Honest limits:** real caches and Pi timing pending; five failures lack dependencies and one is the existing timing guard.

## 2026-11-21 17:00 · Validated the integrated Pi demo · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** recorded fresh integrated-main inference and paired one-frame CNN evidence without changing runtime source.
- **Why it matters:** the selected demo tracks and monitors with reproducible IDs, readable radar and a complete backup.
- **Proof:** Pi headless75.601–83.275FPS; full hard720 recording36.809FPS; all MOT bytes preserved; host430 tests passed, eight skipped.
- **Slide idea:** show the full1375frame backup beside pooledIDF1.800330 and the rejected CNN tradeoff.
- **Honest limits:** reused practice clips; native failed-fence teardown and blind generalization remain unmeasured.

## 2026-11-21 16:52 · Completed one-frame CNN ablation · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** completed the second 20-epoch L4 Colab run, verified both model exports and backed up the full evaluation.
- **Why it matters:** the demo configuration follows measured stable-ID results rather than patch-filter accuracy alone.
- **Proof:** one-frame CPU export error 8.46e-6; final tree 432 tests passed, six skipped; real Pi kept nine switches with only one fewer false-positive row.
- **Slide idea:** show why CNN off remains the global recommendation after both ablations.
- **Honest limits:** three reused practice clips; no claim of unseen-video generalization.

## 2026-11-21 16:38 · Checked the final pipeline with motion history off · Taha
- **What:** Integrated the restored deployment default and linked the README to its measured Pi comparison.
- **Why it matters:** The demo setup and its documentation now agree on the setting used for the stable-ID baseline.
- **Proof:** All 438 tests passed on Mac arm64 with FFmpeg 7.1 and again with 9.0 after integrating the default change.
- **Slide idea:** Pair the saved Pi score with the revision and setting used for that recording.
- **Limit:** These integration tests ran on the host. The saved hardware measurements used their recorded revisions.

## 2026-11-21 16:36 · Verified the saved Pi comparison alongside runtime fixes · Taha
- **What:** Integrated the hardware report and independently re-scored all six recordings from its saved output.
- **Why it matters:** The historical Pi comparison and the host cleanup tests answer different questions about the demo.
- **Proof:** Pooled IDF1 reproduced at 0.800330 and 0.778664 for the two recorded settings. The combined Mac arm64 suite passed all 438 tests with FFmpeg 7.1.
- **Slide idea:** Show identity scores beside the three clip names and identify the source revision.

## 2026-11-21 16:35 · Preserved explicit experimental reproduction · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Made historical cached-replay commands explicitly select both motion weights after the default changed.
- **Why it matters:** Re-running a comparison must still test its two stated settings.
- **Proof:** Independent source review and all 37 existing motion-history tests passed; benchmark explicitly enables weight2.
- **Slide idea:** Show the controlled baseline and optional experiment as two explicit settings.
- **Honest limits:** Documentation correction; no new accuracy or hardware measurement.

## 2026-11-21 16:34 · Kept previous results when video cleanup fails · Taha
- **What:** The pipeline closes its decoder and writer before publishing the recording and six-column output. A locked scratch file preserves the original error.
- **Why it matters:** A failed recording cannot replace the previous demo during decoder shutdown.
- **Proof:** Two failure cases reproduced before the caller fix and passed after it. All 438 host tests passed with FFmpeg 7.1 and again with 9.0 on Mac arm64.
- **Slide idea:** Show the previous recording and the error reported by an interrupted run.
- **Limit:** Hardware timeout recovery was exercised with a simulated device.

## 2026-11-21 16:34 · Kept experimental motion matching opt-in · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Restored the validated zero-weight deployment default and explicitly enabled motion history in its existing feature benchmark and tests.
- **Why it matters:** Actual deployed detections favor the baseline for overall identity continuity, despite one fewer switch with the experiment.
- **Proof:** Pi pooled IDF1 0.800330 versus 0.778664; 413 host tests passed, four skipped; default cached outputs match explicit zero byte for byte.
- **Slide idea:** Show both accuracy and switch counts, with the feature available for independent experiments.
- **Honest limits:** Three reused practice clips; complete integrated-runtime Pi validation remains separate.

## 2026-11-21 16:32 · Reconciled hardware gate with CNN export records · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Kept the isolated Pi motion comparison alongside the newly merged training/export report without changing either source implementation.
- **Why it matters:** Hardware adoption evidence stays separate from classifier and export validation.
- **Proof:** Combined host suite411 passed,6 skipped; only documentation differs from main3106254.
- **Slide idea:** Show the fixed deployed-detector identity result with its pinned source and model versions.
- **Honest limits:** Full-current-main runtime validation is still a separate step.

## 2026-11-21 16:29 · Safer runtime failure recovery · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Retained asynchronous buffers until confirmed completion and bounded decoder diagnostics and teardown.
- **Why it matters:** A failed inference must preserve evidence and buffer ownership while the video demo reports a useful error.
- **Proof:** Full host suite 312 passed, 2 skipped with both FFmpeg 7.1 and 9.0; failed-fence lifetime and exact lossless-pixel tests pass.
- **Slide idea:** Show normal ordered inference beside a controlled failure that keeps buffers alive until safe cleanup.
- **Honest limits:** Fake Hailo failure tests on Mac arm64; native Pi failure recovery and new throughput not measured.

## 2026-11-21 16:29 · Preserved the Colab and cached-video checks in the Pi branch · Taha
- **What:** Integrated the two latest reports and their regression tests into the Pi review branch.
- **Why it matters:** Readers can trace each result to the model and tracker that produced it.
- **Proof:** On Mac arm64, all 50 CNN and Colab resume tests passed. The combined suite passed 425 tests and reproduced the known decoder comparison failure.
- **Slide idea:** Label each result with its recording, tracker revision and hardware.

## 2026-11-21 16:29 · Checked motion history with actual Hailo detections · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Compared the new tracker at two fixed motion settings in a copied Pi runtime while preserving the original comparison stage.
- **Why it matters:** A synthetic crossing improvement must also preserve stable identities with the deployed detector.
- **Proof:** Actual cal500 pooled IDF1 0.800330 at motion0 versus0.778664 at default2; switches9→8; six complete runs;404 host tests passed,6 skipped; docs/archive/PI_MAIN_MOTION_AB.md.
- **Slide idea:** Contrast the actual hardware identity tradeoff with the separate cached and synthetic evidence.
- **Honest limits:** Three reused clips; isolated tracker substitution, not full-current-main validation or parameter tuning.
## 2026-11-21 16:24 · Reconciled CNN and tracking evidence · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** retained both validated reports while clarifying the detector-cache provenance used for the CNN box check.
- **Why it matters:** judges can distinguish real Pi inference from provided cached detections.
- **Proof:** each evaluation cache records a matching detector SHA-256; full CNN tree previously passed 413 tests, four skipped.
- **Slide idea:** label cache-based and actual-hardware results separately.
- **Honest limits:** cache video linkage records size and modification time; one-frame training continues.

## 2026-11-21 16:23 · Checked new motion history on real detection caches · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Compared current-main defaults with motion history disabled on the same three recorded detection streams.
- **Why it matters:** Synthetic crossing gains need checks against the detections used in our demonstration.
- **Proof:** All three prediction files are byte-identical; pooled IDF1 0.780364, seven switches; 406 host tests passed, four skipped.
- **Slide idea:** Show fixed-input parity beside the separate pending current-main Pi check.
- **Honest limits:** Cached 832-pixel detections on Mac CPU, not new Hailo inference or independent held-out evidence.

## 2026-11-21 16:22 · Connected Pi results to the tested tracker revision · Taha
- **What:** Reconciled the original Pi pipeline records with the calibration, CNN and motion-history reports on main.
- **Why it matters:** The original Pi measurements predate the tracker update in PR #27.
- **Proof:** On Mac arm64 with FFmpeg 7.1, the combined suite passed 418 tests and reproduced the known decoder pixel comparison failure.
- **Slide idea:** Identify the tracker revision beside the measured throughput.

## 2026-11-21 16:21 · Verified CNN exports and safe Colab resume · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** preserved the trained CNN checkpoint, fixed CPU export comparisons and restored completed models before fresh Colab runs.
- **Why it matters:** reproducible checks prevent unnecessary retraining and keep the live demo on the measured stronger pipeline.
- **Proof:** 413 tests passed, 4 skipped on Mac arm64 CPU; unchanged CNN export differs from its matching CPU reference by at most 5.54e-6.
- **Slide idea:** show the export check and the real Pi result supporting CNN off.
- **Honest limits:** one-frame ablation continues; three-frame patch recall is not tracking performance.

## 2026-11-21 16:16 · Kept paired CNN results separate from new tracker code · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Reconciled current-main documents while retaining the original model and runtime hashes for the Pi comparison.
- **Why it matters:** New tracker changes cannot silently inherit an earlier hardware accuracy claim.
- **Proof:** Combined host suite404 passed,6 skipped; only documentation differs from main22711dd.
- **Slide idea:** Show the frozen paired configuration alongside the separately pending current-main validation.
- **Honest limits:** Current-main motion history and interim practice-trained detector are not measured by this F3 result.

## 2026-11-21 16:11 · Measured CNN effect on actual Pi identities · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Compared the same frozen F3 filter on both deployed HEFs across all three complete practice videos.
- **Why it matters:** A classifier that rejects clutter must also preserve the evidence needed for stable drone IDs.
- **Proof:** Actual Pi500HEF pooled IDF1 0.800330 off versus0.730255 on; six full runs, no caps;367 host tests passed,6 skipped; docs/archive/CNN_PI_AB.md.
- **Slide idea:** Show the paired identity result beside the selected500HEF/CNN-off demo.
- **Honest limits:** Three reused practice clips; no threshold tuning, independent generalization or mAP claim.
## 2026-11-21 16:11 · Interim YOLO26n detector shared for the recovery work · Murk229 (AI: Claude Opus 5.5 + Claude Sonnet subagents)
- **What:** added a small fine-tuned drone detector (`weights/yolo26n_drone_b960.pt`, 5.5 MB) with a one-page setup guide, so the ID-recovery work can test with better boxes while the YOLOv8s fine-tune continues.
- **Why it matters:** case 2 (drones leaving and re-entering) can now be tuned on real detector output, so we track and monitor with fewer lost IDs.
- **Proof:** held-out hard clip: detector F1 0.810 (precision 0.947, 16 false alarms); with the team ID layer IDF1 0.603, MOTA 0.667, 6 ID switches; overall 3 clips IDF1 0.764. `run_pipeline.py` 11.0 fps end to end on a laptop RTX 3050 Ti. Tests: 280 passed, 13 failed (temp-dir permissions, a speed threshold and an Ultralytics API change on this PC; none touch the detector), 2 skipped.
- **Slide idea:** "same tracker, better boxes": hard-clip IDF1 before vs after the detector swap.
- **Honest limits:** easy/medium clips were partly in the training data; the hard clip still gets 3 IDs for 2 drones; not exported to Hailo yet; Ultralytics is AGPL-3.0. Measured before merging PRs #21–#27 (tracking defaults, Kalman audit, Case 2 benchmark, crossing motion); not re-run after.

## 2026-11-21 16:02 · Reduced noisy crossing ID swaps · Almoez (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** used reliable recent speed and direction to help assign competing drone detections.
- **Why it matters:** keeps track and monitor identities more consistent during close passes.
- **Proof:** AMD EPYC 9V74 Linux CPU: 203 targeted passes; full suite 404 passed/3 failed/3 skipped; fresh crossing switches 8→0 across 30 synthetic runs.
- **Slide idea:** show before/after crossing IDs beside the paired results in docs/archive/CROSSING_MOTION.md.
- **Honest limits:** dense/overtaking regressions remain; synthetic only, no real-video or Pi validation; full-suite failures documented.

## 2026-11-21 16:01 · Kept training footage out of the pooled Case 2 comparison · Taha
- **What:** The benchmark guide and teammate handoff identify which checkpoints qualify for a three-clip held-out comparison.
- **Why it matters:** The interim B960 detector saw easy and medium during training. Including those clips would mix training performance with held-out results.
- **Proof:** The model card records the overlap. On Mac arm64, 373 tests passed and two saved prediction sets scored against the same 11 labeled returns.
- **Slide idea:** Show the three clip names alongside the checkpoint's training split.

## 2026-11-21 15:56 · Preserved calibration and Case 2 evidence together · Waleed (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** integrated the new calibration records from main and kept the measured Case 2 comparison.
- **Why it matters:** the team can trace detector calibration and returning-drone IDs to their respective runs.
- **Proof:** Windows Intel Core i5-1145G7 CPU, 358 tests passed, 13 failed, and 2 skipped. The test outcomes match the previous verified branch run.
- **Slide idea:** cite the appropriate measurement for each detector and tracker configuration.

## 2026-11-21 15:54 · Rechecked the Case 2 benchmark on current main · Waleed (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** brought the team's latest tracking defaults into the benchmark branch and kept both presentation records.
- **Why it matters:** teammates can review the benchmark alongside the latest tracker changes.
- **Proof:** Windows Intel Core i5-1145G7 CPU, updated branch 358 tests passed, updated main 351 passed, and both had the same 13 failures and 2 skips.
- **Slide idea:** use the shared quick-test detections to show which tracker retained the original ID.

## 2026-11-21 15:50 · Measured how often returning drones keep their ID · Waleed (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compared BoT-SORT and SkyTracker using the same YOLO detections and all labeled returns, with a reusable benchmark and teammate handoff.
- **Why it matters:** shows whether the same drone can be tracked after leaving the picture.
- **Proof:** Windows Intel Core i5-1145G7 CPU, quick-test practice videos: 1/11 IDs retained by BoT-SORT versus 5/11 and 6/11 by SkyTracker with camera correction off and on. Seven new tests passed. Full suite: 351 passed, 13 failed, 2 skipped, with the same failed tests on base main.
- **Slide idea:** show the matched return counts beside one frame where SkyTracker kept the original ID.
- **Honest limits:** practice footage and quick-test weights. Marc's and Waleed's final checkpoints and live Pi speed still need their own measurements.

## 2026-11-21 15:51 · Clarified validation and timing boundaries · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** stated exactly what the compiler timers include and identified the HUD validation as a 150-frame prefix check.
- **Why it matters:** keeps the measured track and monitor evidence precise.
- **Proof:** existing timed output-stage logs and byte-identical prefix evidence; source behavior unchanged; current host suite 360 passed, 6 skipped.
- **Slide idea:** keep timing labels and validation scope next to the results.

## 2026-11-21 15:50 · Reconciled model validation with current tracking records · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** retained the paired calibration results alongside the latest tracking-default review records.
- **Why it matters:** keeps the measured model tradeoff and current track and monitor pipeline review consistent.
- **Proof:** merged current-main host suite: 360 passed, 6 skipped; all original device evidence retained.
- **Slide idea:** show the two detector variants with their full paired practice scores.
- **Honest limits:** async hardware timings refer to the frozen staged source documented in the handoff.

## 2026-11-21 15:46 · Completed 500-image calibration and measured all three clips · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compiled the corrected 500-entry model, retained the original 64-entry model, and evaluated both on all three complete practice videos with identical pipeline controls.
- **Why it matters:** gives track and monitor a measured hardware model choice with its tradeoffs visible.
- **Proof:** Pi 5 + Hailo-8: 500/64 pooled IDF1 0.800330/0.738428, MOTA 0.749374/0.753547, nine switches each; new model 39.84 FPS including medium 720p radar encode. All 2,599 frames processed; host suite 353 passed, 6 skipped.
- **Slide idea:** show all three paired identity scores and keep the medium-video/MOTA regression visible.
- **Honest limits:** reused practice clips, CNN/cloud off, mAP unmeasured; 500 improves hard/pooled identity but is not uniformly better.
## 2026-11-21 15:46 · Cloud-off replay ignores stale map paths · Taha
- **What:** The offline baseline skips probability maps whenever the cloud is disabled and reports that setting in its metadata.
- **Why it matters:** A saved experiment command can run the baseline even after its map directory moves.
- **Proof:** The CLI and direct replay produced identical files with a missing map directory. The combined Mac arm64 suite passed 366 tests.
- **Slide idea:** Show the baseline run beside its recorded settings.

## 2026-11-21 15:42 · Readable radar at recording size · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Draw the HUD at encoded resolution while projecting original tracking coordinates into the rendering copy.
- **Why it matters:** IDs and the radar legend stay readable in the720p presentation backup.
- **Proof:** Actual Pi150-frame720p clip decoded fully; MOT bytes match the previous reference exactly;297 host tests passed.
- **Slide idea:** Show the readable300×210px radar beside the source-coordinate tracking evidence.
- **Honest limits:** Short visual validation; sustained figures remain the earlier measured runs.

## 2026-11-21 15:31 · Kept compiler fixes with the real-time pipeline · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Reconciled the latest calibration-count fix with the ordered Pi pipeline and preserved both result records.
- **Why it matters:** New calibration experiments can use the validated pipeline without losing the deployed model baseline.
- **Proof:** Combined host suite:297 passed,7 skipped; compiler files exactly match current main.
- **Slide idea:** Keep the original model baseline beside the separately labeled500-entry experiment.
- **Honest limits:** All published pipeline measurements here still use the original64-entry HEF.

## 2026-11-21 15:29 · Matched the tracker’s practice replay outputs · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** The offline evaluation and demo commands keep the experimental cloud off by default.
- **Why it matters:** The team can reproduce the IDs and boxes shown in a replay.
- **Proof:** Both entry points produced identical tracking files across three practice clips in each camera mode on Mac arm64. The cloud-defaults branch passed 301 tests.
- **Slide idea:** Show the same clip and its matching evaluation output side by side.
- **Honest limits:** All six comparisons used cached detections.

## 2026-11-21 15:28 · Kalman and matching stress tests · Almoez (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added independent filter/matching tests and reproducible synthetic tracking checks.
- **Why it matters:** measures when we retain drone IDs and where close passes cause confusion.
- **Proof:** Linux AMD EPYC CPU: 64 new tests passed; 100 exhaustive matching comparisons; 270 sequences, 31,230 frames.
- **Slide idea:** show steady motion beside crowded crossings with IDF1 0.991 versus 0.326.
- **Honest limits:** synthetic inputs only; full suite has 3 failures and 3 skips; no real-video or Pi accuracy claim.

## 2026-11-21 15:28 · Complete Pi pipeline runs above video rate · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Added ordered async Hailo inference, explicit camera mode and a 720p radar backup without changing submitted coordinates.
- **Why it matters:** The complete custom detector and identity pipeline can process recorded video faster than its 30 FPS source rate.
- **Proof:** Pi actual default:73.9–83.6FPS across three clips; hard720p backup34.0FPS; pooled IDF1 0.738; sustained recording39.48FPS over126s;295 tests passed.
- **Slide idea:** Play the hard-video backup beside measured throughput and the six-column identity evidence.
- **Honest limits:** CNN/cloud off; original64-entry calibration HEF; three practice videos; soft temperature limit appeared in sustained tests.

## 2026-11-21 15:17 · Confirmed the SDK uses all requested calibration images · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** validated the calibration-count fix on the real CPU compiler while preserving the deployed 64-entry model.
- **Why it matters:** makes calibration reproducible before comparing detector quality for track and monitor.
- **Proof:** DFC 3.34 Statistics Collector reports 500 entries; combined current-main host suite: 289 passed, 6 skipped.
- **Slide idea:** show the requested count and actual SDK count together, then keep model variants clearly labeled.
- **Honest limits:** the 500-entry run is still executing; no new HEF or accuracy result is claimed.

## 2026-11-21 15:14 · Compared detector backends and repaired calibration count · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compared existing float ONNX and Pi HEF at matching detector controls, verified checkpoint parameters, and fixed the calibration CLI to forward the actual image count to the SDK.
- **Why it matters:** prevents an unsupported quantization-loss claim and makes the requested calibration count real for track and monitor deployment.
- **Proof:** full medium video: float/HEF IDF1 0.818478/0.830409; 127 shared parameter tensors match exactly. Two regressions reproduced before the fix; host suite 205 passed, 6 skipped.
- **Slide idea:** matching-input float versus hardware result, with the older 832 configuration shown separately.
- **Honest limits:** one reused practice video; mAP unmeasured; new explicit 500-entry calibration run not completed yet.
## 2026-11-21 15:13 · Integrated the camera-correction benchmark · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Added the evaluator comparison to the shared Pi and pipeline results.
- **Why it matters:** The team can reproduce the ground-truth-box comparison and identify which runs used camera correction.
- **Proof:** All 293 combined tests passed on Mac with FFmpeg 7.1.
- **Slide idea:** Compare evaluator results with camera correction on and off.
- **Honest limits:** FFmpeg 9.0 rejected the Pi benchmark decoder’s legacy -vsync option in four tests.

## 2026-11-21 15:10 · Camera correction switched off by default after Pi A/B tests · Almoez (AI: Claude Opus 5.5)
- **What:** the ID-layer evaluator and Pi benchmark now track without camera correction unless `--camera-correction on`; tested first on perfect boxes and on simulated imperfect detections.
- **Why it matters:** steadier drone IDs while we track and monitor, about 9 ms per frame saved on the Pi, and the same result on every machine.
- **Proof:** Pi 5 CPU, practice videos: perfect boxes IDF1 0.768 → 0.872; simulated detector errors, off better in 4/4 seeds (+0.111 mean IDF1). Tests: 181 passed, 2 failed only because Ultralytics was not installed (Mac arm64, Python 3.12).
- **Slide idea:** "We measured before keeping a feature": on/off bars per seed, plus ms per frame on the Pi.
- **Honest limits:** not yet checked on real detector output; ID switches are not consistently lower, so re-entry decisions remain the main error; the Pi throttled at 82.9 °C during the runs.

## 2026-11-21 14:52 · Pi check: tracker is fast, camera correction costs IDs and time · Almoez (AI: Claude Opus 5.5)
- **What:** ran the ID-recovery layer on the Raspberry Pi 5 CPU with perfect boxes (the gt answers) to time it and to compare camera correction on vs off.
- **Why it matters:** shows where the Pi spends time while we track and monitor, and that today's camera correction lowers ID consistency before any detector error is involved.
- **Proof:** Pi 5 CPU: CameraMotion 8.0–9.2 ms/frame, tracker 0.70–0.91 ms; pooled IDF1 0.872 (correction off) vs 0.768 (on), medium 0.999 vs 0.725 (docs/RESULTS.md). Tests: 180 passed, 2 failed only because Ultralytics was not installed (Mac arm64, Python 3.12).
- **Slide idea:** "IDF1 with perfect detections: camera correction on vs off" beside "ms per frame on the Pi".
- **Honest limits:** perfect boxes only, not real detections; no end-to-end FPS with the Hailo; the Pi hit its soft temperature limit (77.9 °C) during the runs.

## 2026-11-21 15:11 · Combined the Pi benchmark and pipeline results · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Reconciled the compiler and tracking pipeline records.
- **Why it matters:** The presentation can show how throughput changes when the complete tracker runs.
- **Proof:** The combined Mac test suite passed 288 tests and skipped four.
- **Slide idea:** Show the detector benchmark beside the full tracking measurement.

## 2026-11-21 15:05 · Hailo detector reaches the complete tracking pipeline · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Added an optional compiled Hailo detector to the existing video, stabilization, identity and radar command.
- **Why it matters:** Measures the complete custom detector path rather than borrowing an accelerator-only benchmark.
- **Proof:** Pi 5 + Hailo-8, full medium 713 frames: 17.776 FPS, IDF1 0.830409, MOTA 0.903101, 6 switches; Mac suite 266 passed, 2 skipped.
- **Slide idea:** Show the real custom-HEF radar recording and separate throughput from identity accuracy.
- **Honest limits:** Synchronous path is below 30 FPS; CNN/cloud off; async/decode optimization remains next.

## 2026-11-21 14:25 · Reconciled cloud and pipeline review branches · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Kept the measured cloud tools alongside the one-command pipeline and retained their aligned PD cache validation.
- **Why it matters:** Both review branches can land without dropping evaluation evidence or the baseline demo path.
- **Proof:** Darwin arm64 CPU: combined suite 249 passed, 2 skipped; cloud source/adapter/PD utility exactly match the reviewed cloud branch.
- **Slide idea:** Show the default no-cloud command and measured cloud comparison side by side.
- **Honest limits:** Cloud remains experimental and disabled by default.

## 2026-11-21 14:23 · One-command tracking and radar backup · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** Added a video-to-six-column tracking command with optional CNN/cloud and a recorded radar view.
- **Why it matters:** Reproduce stable-ID tracking and keep an offline presentation backup ready.
- **Proof:** Darwin arm64 CPU: 241 tests passed; cached practice IDF1 0.721, MOTA 0.781, 4 switches; full hard backup decoded 1,375 frames.
- **Slide idea:** Show the drone ID box beside the sky radar, then the same six-column evidence file.
- **Honest limits:** CNN/cloud are opt-in; cached replay is not detector FPS; Hailo backend is not integrated here.

## 2026-11-21 14:30 · Verified cloud against merged CNN code · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** preserved the merged CNN work and independently repeated the cloud comparison.
- **Why it matters:** keeps the stronger tracker as the demo choice while making experiments reproducible.
- **Proof:** cached practice replay reproduces IDF1 0.720636 / 0.633149 / 0.633149 for A/B/C; baseline_eval.py independently scores A; merged suite: 243 passed, 2 skipped.
- **Slide idea:** show baseline radar backup with the measured cloud limitation.
- **Honest limits:** no completed Colab CNN checkpoint or custom Pi HEF is available.

## 2026-11-21 14:06 · Measured cloud recovery before trusting it · Taha (AI: Codex gpt-6)
- **What:** compared cloud-assisted identity recovery against the same tracker without cloud and made an offline radar-overlay demo.
- **Why it matters:** measured evidence prevents false confidence when we track and monitor returning drones.
- **Proof:** Darwin arm64 CPU: pooled IDF1 0.721 without cloud versus 0.633 with cloud; 4 versus 10 identity switches; 202 tests passed; docs/RESULTS.md and .agent/cloud_results.md.
- **Slide idea:** show the hard-video radar overlay beside the honest ablation and a correct return rejected by the cloud.
- **Honest limits:** cloud currently worsens recovery; only three practice videos, no live or Pi speed measurement, and identity probabilities are not calibrated.

## 2026-11-21 15:02 · Reconciled deployment status with measured device results · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** updated the earlier pending-status notes to the completed custom HEF benchmark and retained artifact-specific compatibility limits.
- **Why it matters:** keeps the team's deployment handoff consistent with the measured track and monitor demo.
- **Proof:** Mac arm64 host suite: 203 passed, 6 skipped; Pi deployment evidence is recorded in docs/RESULTS.md.
- **Slide idea:** use the completed custom detector deployment status beside its measured throughput.
- **Honest limits:** compatibility is verified for this artifact; quantized accuracy and full pipeline validation remain separate.

## 2026-11-21 15:00 · Ran our custom drone detector on the Pi · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** compiled the existing drone ONNX with DFC 3.34, recovered from a runtime setup failure using its saved checkpoint, and verified real Pi execution on existing HailoRT 4.23.
- **Why it matters:** replaces the stock model speed estimate with a measured custom detector deployment for track and monitor.
- **Proof:** Pi 5 + Hailo-8 custom detector + placeholder tracker: 115.76 FPS, 36.68/45.17 ms p50/p95, 683 measured frames, 1,152 valid six-column MOT rows; infer-only 128.95 FPS. Host tests: 203 passed, 6 skipped.
- **Slide idea:** show the custom detector running beside measured Pi throughput and the six-column output.
- **Honest limits:** CPU NMS; reduced-optimization quantized accuracy pending; these timings exclude CNN and the final ID-recovery tracker.

## 2026-11-21 14:51 · Preserved quantization and fixed compiler runtime setup · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** saved the custom detector's quantized checkpoint and added a compile-only retry after fixing a missing Colab environment variable.
- **Why it matters:** avoids repeating completed preparation and keeps deployment failures recoverable.
- **Proof:** x86 Colab CPU: quantization completed in 218.11 s; saved HAR 211,087,360 bytes. Mac suite: 203 passed, 6 skipped; two persistence checks passed.
- **Slide idea:** show completed detector preparation and the remaining hardware compilation stage.
- **Honest limits:** no custom HEF or Pi benchmark yet; reduced CPU optimization still needs accuracy validation.

## 2026-11-21 14:47 · Started the custom detector compile on a separate CPU runtime · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** used the authorized DFC 3.34 wheel in an isolated x86 Colab environment, verified uploaded inputs, and added Drive API recovery with checkpoint persistence.
- **Why it matters:** advances custom detector deployment while keeping the CNN GPU run separate and retaining recovery evidence.
- **Proof:** Colab CPU: ONNX translation 8.09 s, parsed HAR 44,974,080 bytes; 500 train JPEGs prepared, 64 consumed at CPU optimization level 0. Mac suite: 203 passed, 6 skipped; two persistence-path checks passed.
- **Slide idea:** show the verified ONNX-to-HAR milestone before the remaining HEF and Pi benchmark stages.
- **Honest limits:** compilation and custom Pi performance pending; default YOLOv8 NMS confirmed on CPU; reduced optimization needs accuracy evaluation.

## 2026-11-21 14:24 · Reconciled Pi deployment records with the current pipeline · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** resolved shared documentation conflicts while preserving both the current detector/tracker work and Pi benchmark records.
- **Why it matters:** the measured hardware fallback and remaining custom compilation step stay reviewable alongside the team's latest work.
- **Proof:** Mac arm64, Python 3.13: 203 tests passed, 6 skipped; compiler, benchmark and tracker syntax checks passed.
- **Slide idea:** show the pipeline with a measured stock Pi fallback and clearly marked custom compile checkpoint.
- **Honest limits:** custom HEF unavailable; DFC 3.33 and an x86 compiler session are still needed.

## 2026-11-21 14:30 · Drone IDs survive close passes; reviewed and checked for overfitting · Taha (AI: Codex gpt-6.1-sol + Antigravity, reviewed by Claude)
- **What:** sky-coordinate tracker with joint re-entry matching; cross-model review fixed 8 bugs (incl. two crossing drones being merged into one box); leave-one-video-out tuning check.
- **Why it matters:** a drone that leaves and comes back keeps its ID, and two drones crossing both stay visible. That is what the CTOs will test with 5-10 drones.
- **Proof:** Mac arm64 CPU, practice videos: IDF1 0.487 → 0.721, ID switches 36 → 4, IDs 63 → 9 (BoT-SORT baseline → ours); held-out LOO IDF1 0.819 vs shared 0.820; tracker 0.16 ms/frame; 142 tests pass; docs/RESULTS.md.
- **Slide idea:** BoT-SORT vs ours on the medium clip: drone exits the right edge and returns, 1 ID vs new ID; plus a crossing clip with 2 boxes kept.
- **Honest limits:** only 3 practice videos; hard video still has 4 switches from a near-threshold re-entry cascade; no appearance cue yet; end-to-end and Pi FPS not re-measured.

## 2026-11-21 14:08 · Drone confidence checker trains on Colab GPU · Taha (AI: Codex wrote it, Claude reviewed)
- **What:** one resumable Colab notebook mines patches (harder false-alarm examples at YOLO conf 0.001), trains the three-frame and one-frame checkers, and scores them on the practice videos.
- **Why it matters:** full-data training on a GPU instead of a laptop, so the false-alarm numbers we show for track and monitor come from the real model.
- **Proof:** `notebooks/train_cnn_colab.ipynb`; Mac partial run (3 epochs, stopped): Fara val AUC 0.960, 98.0% recall, 69% negatives rejected.
- **Slide idea:** before/after false alarms per minute with the same recall, three-frame vs one-frame.
- **Honest limits:** Colab results pending; Pi/Hailo timing not measured.

## 2026-11-21 13:36 · Faster drone confidence checks with a fixed gate · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** made image crops cheaper, added a fixed confidence gate and workload cap, and preserved patch selections for fast recropping.
- **Why it matters:** reduces checking time for track and monitor while keeping false-alarm comparisons reproducible.
- **Proof:** Mac M3 CPU: 84 tests passed; 16-box crop time 34.02→4.71 ms; easy-video 150-frame CNN mean B/G/GG 1.92/0.13/0.09 ms per frame.
- **Slide idea:** show identical boxes with the crop-time reduction and the fixed-gate timing comparison.
- **Honest limits:** smoke model did not reduce false alarms; full Fara accuracy and Pi/Hailo timing remain unmeasured.

## 2026-11-21 13:30 · Check tuning across held-out videos · Taha (AI: Codex gpt-6)
- **What:** replayed a three-knob grid with one practice video held out at a time and measured single-knob resets.
- **Why it matters:** exposes fragile tuning before we track and monitor unfamiliar drone footage.
- **Proof:** Darwin arm64 CPU: 288 replays in 76.712 s; LOO mean IDF1 0.688 versus final 0.770; final ranks 28/96; 105 tests passed; docs/RESULTS.md.
- **Slide idea:** show held-out easy/medium/hard scores alongside shared final settings, including the hard-video regression.
- **Honest limits:** only three previously used videos; cached replay measures neither live speed nor independent generalization.

## 2026-11-21 13:21 · Fewer broken drone identities on real video · Taha (AI: Codex gpt-6)
- **What:** added re-entry evidence lifecycle hooks and fixed duplicate detections, weak tentative confirmation and inconsistent motion handling using three shared settings.
- **Why it matters:** helps track and monitor returning drones with fewer identity switches and measured evidence for the judges.
- **Proof:** Mac arm64 CPU, practice: IDF1 0.743, MOTA 0.784, 2 switches, 9 IDs, DetF1 0.890; tracker 0.106 ms/frame; 105 tests passed; per-video results in docs/RESULTS.md.
- **Slide idea:** compare BoT-SORT / untuned / final: 36 / 27 / 2 switches, beside the same leave-and-return clip.
- **Honest limits:** 9 IDs for 6 GT IDs, persistent clutter and close-overlap ambiguity; extra videos have no GT and lose 8 output frames; live/Pi speed is not measured.

## 2026-11-21 13:10 · Three-frame drone confidence checker ready for full training · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an aligned three-frame CNN checker, Fara-only patch mining and threshold selection, static ONNX exports, and an evaluation with a one-frame comparison.
- **Why it matters:** gives us a measurable way to reduce false alarms while preserving drone boxes for track and monitor.
- **Proof:** Mac arm64 CPU: 58 tests passed; 200 images per split and one training epoch completed; Fara smoke val retained 98.13% of positives, rejected 6.15% of negatives; easy-video 150-frame CNN mean 4.94 ms/frame.
- **Slide idea:** compare YOLO and CNN confidence on a branch crop and a moving drone, alongside recall and false-alarm counts.
- **Honest limits:** smoke only: easy-video baseline FP removal was 0%, and the lower YOLO cutoff added false boxes; full training, Pi timing and Hailo compilation remain unmeasured.

## 2026-11-21 13:10 · Recover drone IDs after a gap · Taha (AI: Codex gpt-6)
- **What:** added a sky-coordinate tracker with joint ID recovery, a cache-only evaluator, and synthetic tests at different frame rates.
- **Why it matters:** helps track and monitor the same drones after they leave and return, with comparable evidence for the judges.
- **Proof:** Mac arm64 CPU: 77 tests passed; 10 synthetic drones averaged 0.245 ms/frame (p95 0.262), measured over 3,000 frames; GT/no-GT smoke recovered 1 ID across a 2-second gap.
- **Slide idea:** show a drone leave and return with its ID, beside the tracker latency and later practice-video scores.
- **Honest limits:** practice-video accuracy, real stabilization latency, end-to-end FPS and Pi performance are not measured; appearance and belief-grid hooks are empty.

## 2026-11-21 13:07 · Lost-drone possibility clouds · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** lost drones keep weighted ghosts in stabilised sky coordinates; empty sky weakens them and returning detections receive probabilities for each lost ID, a new ID, or uncertainty.
- **Why it matters:** track and monitor through camera motion and temporary disappearances, using established negative-information tracking theory.
- **Proof:** Apple M3 Pro CPU, Python 3.13: 78 tests passed; 200-call means with 10 clouds × 256 ghosts and 10 candidates: step 1.347 ms, posterior 0.196 ms, texture map 0.108 ms.
- **Slide idea:** show ghosts spreading outside the view, fading where the camera sees empty sky, and a returning box scored against lost IDs and a new ID.
- **Honest limits:** synthetic validation only; live SkyTracker integration, probability calibration, tracking accuracy and Raspberry Pi timing are not measured.

## 2026-11-21 12:20 · One-command tracking baseline (ByteTrack + BoT-SORT) · Taha (AI: Codex gpt-6.1-sol wrote it, Claude Opus reviewed)
- **What:** one command scores any YOLO weights with ByteTrack or BoT-SORT on the practice videos, or re-scores saved MOT files (`--score-dir`) so every teammate's numbers are comparable.
- **Why it matters:** we can now prove each change improves stable IDs (IDF1, ID switches) and speed, instead of guessing.
- **Proof:** v8s weights, imgsz 832, conf 0.1, Apple MPS, 3 practice videos: ByteTrack IDF1 0.373, MOTA 0.658, 51 IDSW, 67.5 FPS; BoT-SORT IDF1 0.487, MOTA 0.724, 36 IDSW, 48.0 FPS. 41 tests passed.
- **Slide idea:** "baseline" bar chart (IDF1, ID switches) that later bars (re-ID, tuned Kalman) beat.
- **Honest limits:** 72 predicted IDs for 6 real drones: baseline IDs fragment a lot; MPS numbers, not Pi/Hailo.

# Presentation log

For AI assistants: newest entry on top; template and rules in `AGENTS.md` §1. Every commit adds one entry. The final presentation is built from this file.

## 2026-11-21 14:23 · Located and checked the existing detector exports · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** found existing ONNX exports missed by the first search and corrected the deployment handoff.
- **Why it matters:** the detector export is ready for compiler translation once the matching compiler environment is available.
- **Proof:** two ONNX graphs pass structural checks; 576×1024 export matches all six expected detection heads; host tests 44 passed, 4 skipped.
- **Slide idea:** show the verified export before the remaining HEF compilation step.
- **Honest limits:** graph validation does not establish DFC translation, detector accuracy or device compatibility; DFC 3.33 is still missing.

## 2026-11-21 14:22 · Revalidated the Pi fallback and compile handoff · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** checked the Pi before restarting work, repeated the stock benchmark and documented the missing custom compile artifacts.
- **Why it matters:** preserves a measured track and monitor fallback and makes the remaining deployment step reproducible.
- **Proof:** Pi 5 + Hailo-8 stock model: 124.61 FPS, 21.71 ms median latency, 683 measured frames; Mac host suite: 44 passed, 4 skipped.
- **Slide idea:** show measured Pi throughput beside the custom detector compile checkpoint still needed.
- **Honest limits:** custom HEF unavailable; DFC 3.33 missing (existing ONNX exports subsequently located); stock placeholder tracker does not measure the full pipeline.

## 2026-11-21 13:03 · Queued Hailo inference with ordered tracking · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added reusable async inference slots, ordered frame delivery, and an optional decoder process; repaired the results table.
- **Why it matters:** removes single-frame submission as a throughput limit while preserving stable tracking order for the track and monitor demo.
- **Proof:** Pi 5 + Hailo-8, stock yolov8s_h8.hef, 1080p practice clip: inference 94 → 303 FPS (chip max 310); full pipeline 73 → 135.9 FPS at inflight 4 (p50 31 / p95 40 ms), 124.5 FPS at inflight 2 (p50 21.7 / p95 26.8 ms). 44 tests passed, 4 skipped.
- **Slide idea:** bar chart sync vs async: 73 → 136 FPS end-to-end on the Pi, chip saturated.
- **Honest limits:** stock COCO model, not our drone HEF; above ~125 FPS the CPU (software H.264 decode + Python, ~300% of 400%) is the limit; --decode-proc gave no gain.

## 2026-11-21 12:08 · Pi benchmark and placeholder stable IDs · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added decode, inference and pipelined tracking benchmarks with stage timings, JSON results and six-column MOT output.
- **Why it matters:** measures where the Pi spends time while we track and monitor, and preserves frame coordinates for scoring.
- **Proof:** Mac arm64/Python 3.13: 27 pytest checks passed; compilation and synthetic-video/fake-device pipeline smoke passed.
- **Slide idea:** show the Pi's measured decode/resize/inference/tracking times beside its MOT output after a device run.
- **Honest limits:** Pi FPS and real HailoRT execution are not measured; tracker is a placeholder and ffmpeg execution was not tested locally.

## 2026-11-21 12:08 · Prepared the Hailo compiler handoff · Taha (AI: Codex GPT-6.1 Sol, review Claude; cross-check Gemini via agy)
- **What:** added an ONNX-to-HEF script with image calibration, automatic head matching and saved compilation checkpoints.
- **Why it matters:** gives the team a repeatable path to prepare the drone detector for the track and monitor demo.
- **Proof:** 35 tests passed on Mac arm64 with Python 3.10 (repository tests plus temporary compiler checks); Python syntax checks passed.
- **Slide idea:** show the export, calibration and compile checkpoints beside the Pi demo.
- **Honest limits:** DFC and device performance not measured; default-engine NMS is not verified as on-chip.

## 2026-11-21 13:45 · Quick test found 6,438 missing training images; fixed · Waleed (AI: Claude)
- **What:** the first real quick test of the training notebook showed that only one of the three external drone sets was unpacked; each set now gets its own "unpacked" marker, and training stops if more than 2% of the listed images are missing.
- **Why it matters:** without the fix the full run would have trained on about 6,400 fewer external images than planned (Svanström birds/planes and Anti-UAV), silently.
- **Proof:** quick test on A100, real-only, 3 epochs on 2,000 images: mAP50 0.707, small-drone recall 0.89 (283/318), practice videos detection F1 0.98 / 0.88 / 0.70 (easy/medium/hard), IDF1 0.52 / 0.43 / 0.50 with stock BoT-SORT, 22-30 FPS end to end on the A100; ONNX 576x1024 export passed. Log line "missing files: 6438" before the fix.
- **Slide idea:** "test before you burn 6 GPU hours": the quick test that caught the bug.
- **Honest limits:** 3-epoch numbers only; re-entry same-ID rate is 0 with stock BoT-SORT (our re-entry layer is not in this notebook yet).

## 2026-11-21 13:20 · Train with or without synthetic images · Waleed (AI: Claude)
- **What:** one switch in the training notebook (`USE_SYNTH`) trains the detector with or without our synthetic drone images, and each version saves to its own run folder.
- **Why it matters:** we can show the judges whether pasting synthetic drones onto Pixel frames actually improves detection and tracking, instead of assuming it.
- **Proof:** settings change only; repo tests `python -m pytest -q tests` 39 passed, 2 not run (Ultralytics not installed in this cloud container). Comparison scores: not measured yet.
- **Slide idea:** two bars per practice video: real only vs real + synthetic (IDF1, detection F1).
- **Honest limits:** running both costs two training runs (about 40 Colab units each on an A100 for 6 h).

## 2026-11-21 13:05 · Extra public drone datasets checked and ranked · Waleed (AI: Claude)
- **What:** we reviewed about 30 public drone, bird and multi-drone datasets against their own pages, papers or repos and ranked them against the test footage (ground-filmed Pixel, small drones, open sky) in `docs/archive/research/DATASETS.md`, with a Top 3 to add (MAV-VID, FBD-SV-2024 birds, MCL USC) and a rejected list with one-line reasons.
- **Why it matters:** more of the right data means fewer missed small drones and fewer false alarms on birds, and every licence is written down, so the judges and Fara can see what the detector learned from.
- **Proof:** every row links its source and is marked checked or UNVERIFIED; Fara's data stays about 46% of the training list (computed from documented counts). Repo tests: `python -m pytest -q tests` 39 passed, 2 not run because Ultralytics is not installed in this cloud container (docs-only change).
- **Slide idea:** a "what our detector learned from" table: Fara data first, then external drones, bird negatives and synthetic drones, with licence ticks.
- **Honest limits:** no free ground-filmed multi-drone set with track IDs arrives today; none of the new sets is trained on yet; MAV-VID's zip size and licence are not stated by its authors.

## 2026-11-21 12:35 · No fixed drone count, export follows the real video, comparable scores · Waleed (AI: Claude)
- **What:** after a team review, the training notebook (now v4) always writes six columns, sizes the Hailo export from the practice videos instead of assuming 16:9, finds the video whatever its file name, and also scores with `scripts/eval_mot.py`; our re-entry rules now learn how many drones there are instead of assuming 2.
- **Why it matters:** the system does not break if the final test has more drones or a different video shape, and our numbers line up with the team's baseline score.
- **Proof:** re-entry simulation on the 3 practice videos (simulated detections, 3 seeds, laptop CPU): IDF1 easy 0.887, medium 0.874, hard 0.857 with the count learned vs 0.887 / 0.874 / 0.842 when told the true count; fake 2/6/10-drone clips within 0.03 IDF1. Notebook CPU smoke test passed (odd video name, repo scorer, export shape). Repo tests: `python -m pytest -q tests` 24 passed (cloud Linux x86, Python 3.13).
- **Slide idea:** "We never tell the tracker how many drones there are": one row per video, learned vs told.
- **Honest limits:** simulated detections, not the real detector; the 3 real videos all have 2 drones, so more-drone behaviour is only tested on our fake clips.
## 2026-11-21 12:05 · One training notebook for the detector, explained for the team · Waleed (AI: Claude)
- **What:** one Colab notebook now fine-tunes YOLOv8s at 1024 px on Fara's data plus external and synthetic drone images, then tracks and scores the three practice videos and exports a 576x1024 ONNX for the Hailo-8; `docs/TRAINING.md` explains every setting in plain words.
- **Why it matters:** the whole team, and Fara, can see exactly what the detector learned from and how it was trained, and the export is already in the shape the Pi needs.
- **Proof:** CPU smoke test on a tiny fake dataset: all cells ran, a simulated disconnect resumed at the right epoch, ONNX export passed the checker. Repo tests: `python -m pytest -q tests` 24 passed (cloud Linux x86, Python 3.13; no code changed). Real training metrics: not measured yet.
- **Slide idea:** a table "what the detector saw": Fara data, Pixel frames x3, external sets, synthetic drones, negatives (birds, planes).
- **Honest limits:** no real-data mAP, tracking scores or Pi FPS yet; YOLO11s (option B) not trained.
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
- **What:** merged the three separate research reports into one file, docs/archive/research/RESEARCH_REPORT.md, next to the paper list.
- **Why it matters:** one place to look when a CTO asks "where does this idea come from?" or "was this done before?".
- **Proof:** docs/research/ now holds 2 files (PAPERS.md, RESEARCH_REPORT.md, 62 lines). Tests: none in repo (docs only).
- **Slide idea:** the "Were our ideas done before?" table from RESEARCH_REPORT.md §2 as a prior-art slide.
- **Honest limits:** many sources are existence-checked only (marked "exists"); speed numbers in it are from the papers, not measured by us.
## 2026-11-21 03:20 · Annotated research reading list · Taha (AI: Claude Opus 5.5, Codex, Gemini via agy)
- **What:** added docs/research/ with an annotated paper list (what each paper does, how it helps us) and a research report on re-ID gaps and prior art.
- **Why it matters:** every idea we pitch (negative-information "where the drone isn't" map, joint re-entry matching, radar track score) is tied to a cited source, so we can answer "isn't this just radar?" honestly.
- **Proof:** docs/archive/research/PAPERS.md: 40 entries; 9 marked "checked" (page opened), the rest "exists" or unmarked; 4 AI claims found wrong and listed. Tests: none in repo (docs only).
- **Slide idea:** "We borrowed from radar, cell biology and astronomy" with 3 paper logos and the gap quote from 2503.17237.
- **Honest limits:** most papers are existence-checked only; all speed numbers in the reports are not measured.
## 2026-11-20 22:00 · Common team rules, presentation log and commit check · Marc-Antoine (AI: Claude Opus 5.5)
- **What:** shared AI rules, a commit hook and a GitHub check that make every commit add a log entry, a PR template, the AI workflow doc and a cookbook skill.
- **Why it matters:** any new team project can start with the same rules and the same evidence trail in one copy.
- **Proof:** hook test: a commit without a log change was refused (exit 1).
- **Slide idea:** "Our AI rules travel with us: one repo, one hook, one log."
- **Honest limits:** the hook only runs after `git config core.hooksPath .githooks`; no code changed.
