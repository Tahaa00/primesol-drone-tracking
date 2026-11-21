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
- 2026-11-21 (Taha): Fara's confirmed gt.txt contract uses nine columns with literal 1,1,1; clip xyxy corners before computing width/height and skip boxes with no image overlap.
- 2026-11-21 (Taha): motmetrics 1.4.0 loads Fara nine-column files, but full IoU evaluation fails with NumPy 2 because it calls removed np.asfarray; validate evaluation with NumPy 1.26 on Python 3.11.
- 2026-11-21 (Taha): Hailo's official v2.17 YOLOv8s ALLS uses engine=cpu; NMS integrated into a HEF does not imply on-chip execution. Our compiler leaves engine at the SDK default (DFC 3.33 behavior UNVERIFIED); see scripts/hailo/README.md for primary-source links.
- 2026-11-21 (Taha): HailoRT 4.23 native InferVStreams NMS output is batch → class → rows of normalized y_min,x_min,y_max,x_max,score; infer() already converts raw NMS buffers, so its wall time includes that host work ([primary source](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py)).
- 2026-11-21 (Taha): Async HailoRT 4.23 bindings.output(name).get_buffer() transforms HAILO_NMS_BY_CLASS to a per-class list without a batch axis; allocate reusable buffers from InferModel.output(name).shape and charge get_buffer conversion to postproc ([primary source](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py)).

- 2026-11-21 (Taha): The continuation handoff referred to a missing hailo_compile/HANDOFF.md and DFC 3.33 wheel; inspected local wheel is 3.34.0 and no custom HEF/checkpoint was found locally, on Pi home/tmp, in accessible Drive search, or in an open compiler notebook. Revalidated stock Pi fallback at 124.61 FPS; do not confuse it with custom-model deployment.

- 2026-11-21 (Taha): Correction to prior missing-ONNX note: the initial depth-limited search missed ignored dataset paths. Existing best_576x1024.onnx and best_736x1280.onnx both pass onnx.checker, opset 11, one drone class and expected six head nodes. Hailo staff pairs DFC 3.34 with HailoRT 4.24; 3.34 HEF compatibility on installed 4.23 remains unverified, so retain requested DFC 3.33. See scripts/hailo/HANDOFF.md.
- 2026-11-21 (Waleed): Colab Pro does not keep running after the tab closes (only Pro+ does), so keep the training tab open on an awake laptop. Rates seen on 21 Nov: A100 about 6.8 compute units/h, T4 about 1.2/h; G4 is listed but was not available, H100 not offered on Pro.
- 2026-11-21 (Waleed): Columns, to avoid mixing them up: Fara's gt.txt has 9 columns (`...,1,1,1`), our submitted output has exactly 6 (`frame,id,left,top,width,height`).
- 2026-11-21 (Waleed): Never hard-code the drone count. In our re-entry simulation an ID budget learned from the video (new ID only when every known drone is visible, or a return is physically implausible, e.g. opposite edge within 3 s) matched or beat giving it the true count; a lost track's exit edge should come from its last velocity when the last detections were missed.
- 2026-11-21 (Waleed): Commits from cloud sessions default to the author `Claude <noreply@anthropic.com>`; set `git config user.name/user.email` to your GitHub identity before the first commit (PR #6 slipped through with the default).
- 2026-11-21 (Taha): motmetrics counts an identity switch per GT object: swapping two predicted IDs mid-sequence produces two switches, while changing one object's predicted ID produces one; the existing np.asfarray shim enables scoring on NumPy 2.
- 2026-11-21 (Taha): Both drone tracker YAMLs initialize in Ultralytics 8.3.253 as written; saved six-, seven-, and nine-column MOT predictions can share the inference scorer, with missing predictions treated as all misses.
- 2026-11-21 (Taha): Applying negative information only at the frame-end ghost position biases survival at low FPS; integrating visibility alongside physical motion substeps keeps the active-observation FPS regression within its mass/spread tolerances.
- 2026-11-21 (Taha): For temporal CNN crops, rounding an even-sized crop around `(side-1)/2` with NumPy's ties-to-even rule can turn a seven-pixel camera shift into an eight-pixel crop shift; floor-based origins plus rounded relative sampling shifts undo the synthetic (7,-4) translation exactly. Fara's split manifest also identifies video sequences with trailing numeric frame names, not only `_frame_` names.
- 2026-11-21 (Taha): OpenCV phaseCorrelate can apply its Hanning window to input arrays in place; when reusing a mean-subtracted reference across older frames, pass a copy. Slice interior crops before resizing and correlate at fixed low resolution to avoid box-size-dependent FFT costs; changed alignment still needs renewed validation on Fara.
- 2026-11-21 (Taha): Quantizing context windows to 32 or multiples of 64 makes both 64-pixel patches and 96-pixel search crops use integer resize factors (2× linear upscale for the smallest window); texture/flat negative exclusion must use the quantized window too. Recropping requires saved unrounded boxes plus relative source paths and the full split sequence index, preserving selection metadata instead of re-mining.
- 2026-11-21 (Taha): On Mac arm64 cached replay, high/low duplicate boxes plus weak-only tentative confirmation inflated IDs; shared association prevents active tracks consuming coexisting tentative measurements, and LOST velocity must obey the same speed bound as re-entry gating. Three shared physical knobs and these fixes improved IDF1 0.586→0.743 and IDSW 27→2; no-GT counts alone cannot validate recovered identities.
- 2026-11-21 (Taha): On Mac arm64 CPU, newly installed Ultralytics 8.4.216 rejects the existing tracker config tests' frame_rate constructor argument; keep validation on the already recorded 8.3.253 until the separate baseline integration is updated. This follow-up leaves requirements and existing config tests unchanged.

- 2026-11-21 (Taha): On Darwin arm64 CPU, three-video LOO grid selection gives mean IDF1 0.688 versus shared final 0.770; the all-video winner is 0.5/48/6 (0.855), while final ranks 28/96. The hard-video LOO choice scores below untuned; three already-used practice videos cannot establish independent generalization.
- 2026-11-21 (Almoez): On perfect gt boxes, the post-review CameraMotion lowers pooled IDF1 from 0.872 (identity transform) to 0.768 on the Pi (medium 0.999 → 0.725, 0 → 5 ID switches), and it costs 8–9 ms/frame on the Pi 5 CPU vs ~1.8 ms on Mac; re-check on real detections before keeping it on by default.
- 2026-11-21 (Almoez): The same stabiliser + tracker code gives different ID decisions on Mac (OpenCV 5.1) and Pi (OpenCV 4.10): medium IDF1 0.576 vs 0.718. Small camera-transform differences flip re-entry decisions; score on the Pi before trusting a Mac number.
- 2026-11-21 (Almoez): The Pi 5 reached 77.9 °C and `throttled=0xe0000` (soft temperature limit hit) after a few minutes of CPU benchmarks: fit an active cooler before long demo runs.
- 2026-11-21 (Almoez): The Pi's system Python lacks scipy (needed by skytrack) and motmetrics; a venv with `--system-site-packages` keeps hailo_platform and cv2 and adds them with pip. If ssh from a Mac IDE fails with "No route to host" while Terminal works, enable the IDE under System Settings → Privacy & Security → Local Network.
- 2026-11-21 (Almoez): Simulated detector errors (jitter, 15 % misses, miss bursts, 0.1 false alarms/frame) still favour camera correction off: Pi 4/4 seeds, +0.111 mean IDF1; Mac 6/8, +0.056. ID switches are not consistently lower either way, so the remaining errors are re-entry decisions.
- 2026-11-21 (Almoez): Five minutes of CPU benchmarks pushed the Pi to 82.9 °C with `throttled=0xe0008` (soft temperature limit active right now, not only in the past): cool it before timing anything.


- 2026-11-21 (Taha): Actual DFC 3.34 CPU run confirms default YOLOv8 NMS engine=cpu and optimization level 0 consumes 64 entries despite preparing a 500-image train pool. DriveFS may become mounted after a reported credential-propagation failure; test os.path.ismount before starting an API mirroring watcher, and preserve duplicate output folders until reconciliation.

- 2026-11-21 (Taha): DFC 3.34 on minimal CPU Colab completed quantization, then compile failed immediately with KeyError USER. Initialize USER from getpass.getuser and resume ClientRunner from the saved quantized HAR rather than repeating translation/quantization. Original 211,087,360-byte HAR and error logs persisted.

- 2026-11-21 (Taha): Actual deployment resolves the version uncertainty: DFC 3.34 produced HEF header 2 that both parses and executes on existing Pi HailoRT/firmware 4.23; no upgrade needed. Custom 576×1024 detector + placeholder tracker achieved 115.76 FPS at inflight 4; this does not establish quantized accuracy or full CNN/SkyTracker throughput.

- 2026-11-21 (Taha): The new video pipeline reproduces the existing cached ID-layer pooled IDF1 0.720636 through baseline_eval.py; retaining detector confidence after optional CNN gating preserves tracker score semantics. A matching cache still needs caller provenance verification because legacy NPZ files contain no source-video hash.
- 2026-11-21 (Taha): On Darwin 25.6.0 arm64 CPU, adding lambda=1 cloud -log posterior to SkyTracker's existing lost-ID cost lowers pooled practice IDF1 0.721 to 0.633 with or without texture maps; the existing adapter's P<1e-6 infinity gate rejects real returns, and SkyTracker never uses cloud new_cost. C's >0.95 top-probability bin is correct only 2/10 evaluable times; do not present these percentages as calibrated identity confidence. Evidence: .agent/cloud_results.md and external decision CSVs.

- 2026-11-21 (Taha): Real custom-HEF inference plus CameraMotion/SkyTracker is 17.776 FPS on the full medium Pi clip despite faster accelerator-only benchmarks; same150-frame profiling attributes mean10.34ms decode,28.50ms detector and18.29ms stabilization. Preserve confidence/class and undo actual rounded letterboxing; do not report accelerator-only or cached timing as complete pipeline speed.
- 2026-11-21 (Taha): Controlled 576×1024 medium runs give float ONNX IDF1 0.818478 versus 64-entry HEF 0.830409; the old 832 cache scored 0.961812 but differs geometry/NMS/cached transforms and has no checkpoint hash. Local best.pt matches Drive MD5 and all 127 shared ONNX parameter tensors exactly. Do not attribute the old-cache gap to quantization. Also, preparing N calibration images does not set DFC calibset_size: forward actual array length explicitly in ALLS.

- 2026-11-21 (Taha): Real DFC 3.34 execution accepts explicit model_optimization_config(calibration, batch_size=1, calibset_size=500) and reports all 500 calibration entries; this validates the calibration-count flag fix independently of whether model accuracy improves.

- 2026-11-21 (Taha): identical cached inputs and camera settings yielded identical pipeline and evaluator MOT files on all three clips. The offline cloud experiments historically replayed cached camera transforms even for their no-cloud control.

- 2026-11-21 (Almoez): On Linux AMD EPYC CPU, Kalman posterior checks and 100 exhaustive assignment comparisons pass, while noisy synthetic crossings still swap identities; optimal matching cost is not physical-ID certainty. Exported boxes retain detector coordinates, so filtered-state RMSE improvements do not automatically improve MOT box overlap. See docs/KALMAN_HUNGARIAN_AUDIT.md.

- 2026-11-21 (Taha): Correctly consuming all 500 train calibration entries changes the measured tradeoff: same fixed camera-OFF async pipeline gives pooled IDF1 0.800330 versus 64-entry 0.738428, but medium worsens and MOTA drops 0.753547→0.749374; retain both HEFs and report all three clips. Actual500 full-medium radar throughput is 39.84 FPS on existing HailoRT 4.23; no runtime upgrade or practice-tuned tracker change.
