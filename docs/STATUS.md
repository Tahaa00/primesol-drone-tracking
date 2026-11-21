# STATUS

Claim a task here **before** you start. One owner per task. Update when done or blocked.

PR23 runtime correctness follow-up (Taha, task/pi-runtime-fixes, isolated worktree): owner claims src/primesol/hailo_detect.py, src/primesol/video_stream.py, tests/test_hailo_detect.py, tests/test_video_stream.py, tasks/pi-runtime-fixes.md and required README/STATUS/RESULTS/LEARNINGS/presentation records. Completed reproduced failed async wait lifetime, bounded FFmpeg diagnostics, FFmpeg9 removed -vsync and FFmpeg7 pixel rounding fixes. Host suite312 passed2 skipped under each FFmpeg7.1/9.0; lead integration pending. No Pi access or inference/default changes; original PR branch and E2E docs worktree remain untouched.

Pi continuation (Taha, task/hailo-pi): completed custom HEF compile and device benchmark; source/records include compiler scripts, CPU/API Colab launchers, compile-only recovery, notebook and required docs. DFC 3.34 produced a 9,768,821-byte HEF (header 2) that parses and runs on installed HailoRT/firmware 4.23 without upgrades. Pi full benchmark with custom detector + placeholder tracker: 115.76 FPS at inflight 4, 36.68/45.17 ms p50/p95; 683 measured frames, 1,152 valid six-column MOT rows. Inflight 2: 85.96 FPS; infer-only inflight 4: 128.95 FPS. Quantized accuracy and full CNN/SkyTracker pipeline remain separate validation. Pi slot passed to end-to-end worker; do not shut down while other SSH users remain connected. Evidence/recovery: scripts/hailo/HANDOFF.md.

Cloud integration continuation (Taha, `agent/possibility-cloud`): done, ready for lead review. User-authorized scope: `scripts/cache_pd_maps.py`, new `scripts/eval_cloud.py`, `scripts/render_cloud_demo.py`, `tests/test_eval_cloud.py`, `.agent/cloud_results.md`, `.agent/codex-int.txt`, README index and required STATUS/RESULTS/LEARNINGS/presentation records. Protected tracker, stabilizer and existing evaluators remain read-only. Measured A/B/C pooled IDF1 0.721/0.633/0.633; cloud worsens recovery, no lambda search triggered. 202 tests passed; hard demo and CSV evidence complete. Continuation scope also includes publishing docs/CLOUD_EVALUATION.md, verifying existing measurements and producing a no-cloud radar backup. Original cloud commit pushed; git pull now succeeds; 202 tests passed; fresh A/B/C replay reproduced metric/count results; baseline_eval.py independently rescored A. Preparing review PR and no-cloud radar backup.
Follow-up (same owner/branch): controlled ONNX-vs-HEF medium accuracy check completed without fitting tracker knobs. Scope now also includes tests/test_hailo_compile.py and scripts/hailo/run_cal500_colab.py: fix --calib-size so the actual available calibration-array count explicitly reaches DFC's ALLS calibration config; preserve the validated 64-entry HEF, and run a separate cal500 artifact from the original parsed HAR. Actual SDK Statistics Collector now confirms 500 entries, with execution ongoing. Follow-up branch: task/hailo-calibration-count; the earlier PR16 was merged externally. Combined current-main tests: 289 passed, 6 skipped.

| Task | Owner | Branch | State | Notes |
|---|---|---|---|---|
| Pi benchmark + placeholder tracker | Taha | task/hailo-pi | done (Pi device validated) | Scope: scripts/pi/bench_pi.py, src/primesol/simple_track.py, tests/test_simple_track.py, tasks/hailo-pi.md, .agent/report_bench.md; required STATUS, RESULTS, LEARNINGS, PRESENTATION_LOG and README updates. |
| Async Pi benchmark | Taha | task/hailo-pi | done (Pi sweep measured) | Scope: scripts/pi/bench_pi.py, tests/test_simple_track.py, .agent/report_async.md; STATUS, RESULTS, LEARNINGS, PRESENTATION_LOG and README records. |
| T0 repo skeleton | Taha | main | done | |
| T1 dataset + Colab fine-tune YOLOv8s (and YOLO11s for option B) | Waleed | task/finetune-v4 | in progress | YOLOv8s run on Colab A100 from `notebooks/train_yolo_colab_v4.ipynb` (merges Taha's `task/train-detector` trainer); explained in `docs/TRAINING.md`. YOLO11s not started. |
| Dataset search (extra public drone datasets) | Waleed | task/data-search | in progress | Writes `docs/research/DATASETS.md` only (+ STATUS, PRESENTATION_LOG). Datasets are listed and linked, never committed. |
| T2 tracker tuning (BoT-SORT/ByteTrack) | | task/tracker | open | |
| T3 re-ID gallery for re-entry | | task/reid | open | |
| T4 MOT eval (IDF1, MOTA, IDsw) | | task/eval | open | |
| T5 offline demo fallback (video + cached tracks) | | task/demo-fallback | open | |
| T6 ONNX → Hailo-8 (.hef) export + FPS bench | Taha | task/hailo-pi | complete; PR ready for lead review | DFC 3.34 custom HEF runs on existing HailoRT 4.23; CPU NMS verified. Pi custom detector + placeholder tracker: 115.76 FPS, p50/p95 36.68/45.17 ms. Quantized accuracy/full pipeline remain separate validation. |
| Benchmark YOLOv8s vs YOLO11s on Hailo (FPS + mAP50 on held-out data) | | | open | Decides detector option A vs B |
| MOT / Hailo stack contracts | Taha | agent/fix-mot-hailo | in review (PR) | Scope: types, detector/tracker, run/export/eval scripts, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS, RESULTS, LEARNINGS. |
| MOT six-column default | Taha | agent/mot-6col | in review (PR) | Scope: types, run_tracker, eval_mot, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS. Exactly 6 columns, no confidence, no `--cols` flag. |
| Baseline weights evaluation | Taha | agent/baseline-eval | in review (PR) | Scope: scripts/baseline_eval.py, src/primesol/evaluation.py, tests/test_baseline_eval.py, README.md, PRESENTATION_LOG.md, tasks/baseline-eval.md, STATUS, RESULTS, LEARNINGS. User-authorized baseline evaluation. |
| Possibility cloud (P1) | Taha | agent/possibility-cloud | done (defect fixes) | Scope: new cloud module/adapter, PD-map cache script, synthetic tests, .agent/cloud-report.md, PRESENTATION_LOG.md. Defects reproduced and fixed; full suite passes; live ID-layer and Pi validation pending; no commit or push. Scope also includes tests and required LEARNINGS/RESULTS records. |
| CNN branch filter | Taha | agent/cnn-filter | ready for lead (uncommitted) | User-authorized scope: branchfilter.py, cnn_model.py, cnn_make_patches.py, cnn_train.py, eval_branchfilter.py, test_branchfilter.py; task/report plus README, STATUS, RESULTS, LEARNINGS and PRESENTATION_LOG. 58 tests passed; 200-image/split mining, one-epoch three/one-frame training and easy-video 150-frame eval passed on Mac arm64 CPU. Full training/Pi/Hailo pending. No commits or pushes. Protected ID-layer and shared interface files unchanged. |

| ID-recovery layer (sky tracker) | Taha | agent/id-layer | done; follow-up ready for lead review | Scope: skytrack, eval_idlayer, test_skytrack, PRESENTATION_LOG, STATUS, RESULTS, LEARNINGS, .agent/idlayer reports. Mac arm64 CPU practice: IDF1 0.743, MOTA 0.784, 2 IDSW, 9 IDs; extra 8 IDs/12 re-entries; 105 tests passed. ReentryTerm lifecycle and three shared knobs documented. Cache/stabilizer untouched. No commit. |

Lead (only one who merges): **Taha**

| ID-layer leave-one-video-out check | Taha | agent/id-layer | done; ready for lead review | User-authorized scope: scripts/loo_idlayer.py, .agent/loo_results.md; evaluator scoring imports only if needed; STATUS, RESULTS, LEARNINGS and presentation log. No tracker/stabilizer/test changes. 96 configs, 288 replays in 76.712 s; 105 tests passed; report .agent/loo_results.md; no commit. |
| ID-layer review + fixes + PR | Taha | agent/id-layer | PR open, awaiting review | 8 review bugs fixed; practice IDF1 0.721 / IDSW 4 / 9 IDs; LOO held-out 0.819; 142 tests. |
| Pi ID-layer benchmark + camera correction off by default | Almoez | task/pi-idlayer-bench | PR #18 open | Scope: scripts/bench_idlayer_gt.py, scripts/eval_idlayer.py (`--camera-correction`, default off), tests/test_skytrack.py, tasks/pi-idlayer-bench.md, STATUS, RESULTS, LEARNINGS, DECISIONS, PRESENTATION_LOG. Pi 5 CPU: CameraMotion 8.0–9.2 ms/frame, tracker 0.7–0.9 ms; perfect boxes IDF1 0.872 off vs 0.768 on; noisy detections off better 4/4 seeds on the Pi. skytrack.py and stabilize.py unchanged. |

CNN Colab notebook `notebooks/train_cnn_colab.ipynb` added; full mining/training/eval pending on Colab GPU; no training on Mac.

CNN follow-up 3 by Taha on `agent/cnn-filter` (ready for lead, uncommitted): quantized crop sides, global alignment, confidence cap, provenance/recrop and G/GG evaluation implemented. User-authorized scope includes `.agent/cnn-report3.md` and benchmark box-side options. Mac arm64 CPU: 84 tests passed; before/after 60/100/180 px benchmark, cached easy-video 150-frame B/G/GG/B1 evaluation and no-GT CLI passed. Protected ID-layer files unchanged; no commits/pushes. Full Fara validation and Pi timings pending.

CNN speed follow-up by Taha on `agent/cnn-filter` (ready for lead, uncommitted): optimized branchfilter crops/alignment; extended synthetic tests; added user-authorized `scripts/bench_branchfilter.py` and `.agent/cnn-report2.md`; updated task/README/RESULTS/LEARNINGS. Full suite: 67 passed. Three-frame patches improved substantially, but the Mac 0.15 ms/box target remains unmet; Pi budget unmeasured. Git pull blocked by sandbox access to parent worktree metadata.

End-to-end pipeline (Taha, `task/end-to-end`): ready for lead review. Scope: new scripts/run_pipeline.py, tests/test_pipeline.py, tasks/end-to-end.md; optional cloud modules/tests from existing cloud commit, README and required presentation/results/learnings records. Existing tracker, stabilizer and demo path stay unchanged. Cloud disabled by default; CNN requires frozen validation model card.

End-to-end validation: Darwin arm64 CPU, 241 passed / 2 skipped; all-three-video cached pooled IDF1 0.720636, MOTA 0.781085, 4 switches; full hard radar backup decoded 1,375 frames; actual YOLO 150-frame CPU inference smoke wrote 194 rows. CNN/cloud default off; Hailo backend pending.

Cloud/pipeline branch reconciliation: retained both sets of documentation and newer aligned PD utility. Combined suite: 249 passed, 2 skipped on Darwin arm64 CPU. Cloud source/adapter and PD utility byte-identical to the cloud review branch.

Pi pipeline adapter (Taha, `task/pi-pipeline`): hardware-validated synchronous baseline; optimization in progress. Scope: new src/primesol/hailo_detect.py, tests/test_hailo_detect.py; scripts/run_pipeline.py and tests/test_pipeline.py integration; tasks/pi-pipeline.md, README and required presentation/results/learnings records. Synchronous HailoRT adapter, dynamic HEF shape/classes, same SkyTracker six-column output. Hardware access waits for Pi compiler worker clearance.

Pi adapter validation: actual custom HEF4.23-compatible, full medium713frames17.776FPS, IDF1 0.830409/MOTA0.903101/6switches; radar150frames12.150FPS. Full Mac suite266passed2skipped. New stage measurements identify decode+syncinference+stabilization costs; bounded async/decode overlap next. Scope includes tasks/end-to-end.md backend-limit update.

Pi pipeline optimization scope (authorized continuation): src/primesol/video_stream.py and tests/test_video_stream.py, bounded ordered async inference, explicit FFmpeg comparison decoder, and post-overlay720p recording. OpenCV remains default after FFmpeg changes measured identity assignments. No tracker tuning or held-out fitting.

Pi async follow-up scope also includes explicit camera mode and docs/CLOUD_EVALUATION.md/docs/DECISIONS.md mode provenance. Current main integrated before testing; historical cloud ablation remains correction-on, new pipeline default-off follows the shared decision and actual fixed-HEF A/B. Branch task/pi-pipeline-async supersedes the already-merged PR19 head.

Async/camera/recording follow-up ready for review on task/pi-pipeline-async, based on current main43568e7. Actual original64-calibration HEF default-off pooled IDF1 0.738428/MOTA0.753547/9switches;73.9–83.6FPS across all3full clips; hard720backup34.02FPS. Default-off recording sustained4991frames/126.409s=39.483FPS with soft-temperature-limit flag; correction-on headless sustained47.340FPS. Fullsuite295passed7skipped. Pi benchmark lock released to compiler worker; no shutdown, all other users preserved. Finished CNN and distinct500-calibration HEF remain separate future validations.

Async follow-up integrated main5b23a4c (merged calibration-count fix), preserving compiler files and both appended evidence sets. Combined suite297passed7skipped. Actual additionalEASY/HARD plus pooled3 scoring complete; all benchmark slots released.

Radar readability QA follow-up (Taha): scope scripts/run_pipeline.py overlay-only, existing pipeline regression, README/PRESENTATION_LOG/RESULTS/LEARNINGS/status. Render HUD at final video size while keeping source coordinate transforms, CNN input and MOT unchanged. Pi validation waits for compiler-worker clearance; no sustained reruns.

HUD QA complete: original64HEF hard150frames,1280x720 output decoded fully; MOTbyte-identical pre-change reference prefix; frame80 visually verified readable300x210 radar.297hosttests passed7skipped. Sourceframe/CNN/tracker untouched; Pi benchmark lock released again.

Runtime correction scope extended by lead: scripts/pi/bench_pi.py equivalent -fps_mode replacement; existing four benchmark tests reproduce removed -vsync on FFmpeg9. No hardware measurements or baseline claims changed.
