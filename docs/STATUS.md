# STATUS

Claim a task here **before** you start. One owner per task. Update when done or blocked.

| Task | Owner | Branch | State | Notes |
|---|---|---|---|---|
| T0 repo skeleton | Taha | main | done | |
| T1 dataset + Colab fine-tune YOLOv8s (and YOLO11s for option B) | Waleed | task/finetune-v4 | in progress | YOLOv8s run on Colab A100 from `notebooks/train_yolo_colab_v4.ipynb` (merges Taha's `task/train-detector` trainer); explained in `docs/TRAINING.md`. YOLO11s not started. |
| Dataset search (extra public drone datasets) | Waleed | task/data-search | in progress | Writes `docs/research/DATASETS.md` only (+ STATUS, PRESENTATION_LOG). Datasets are listed and linked, never committed. |
| T2 tracker tuning (BoT-SORT/ByteTrack) | | task/tracker | open | |
| T3 re-ID gallery for re-entry | | task/reid | open | |
| T4 MOT eval (IDF1, MOTA, IDsw) | | task/eval | open | |
| T5 offline demo fallback (video + cached tracks) | | task/demo-fallback | open | |
| T6 ONNX → Hailo-8 (.hef) export + FPS bench | | task/export | open | |
| Benchmark YOLOv8s vs YOLO11s on Hailo (FPS + mAP50 on held-out data) | | | open | Decides detector option A vs B |
| MOT / Hailo stack contracts | Taha | agent/fix-mot-hailo | in review (PR) | Scope: types, detector/tracker, run/export/eval scripts, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS, RESULTS, LEARNINGS. |
| MOT six-column default | Taha | agent/mot-6col | in review (PR) | Scope: types, run_tracker, eval_mot, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS. Exactly 6 columns, no confidence, no `--cols` flag. |
| Baseline weights evaluation | Taha | agent/baseline-eval | in review (PR) | Scope: scripts/baseline_eval.py, src/primesol/evaluation.py, tests/test_baseline_eval.py, README.md, PRESENTATION_LOG.md, tasks/baseline-eval.md, STATUS, RESULTS, LEARNINGS. User-authorized baseline evaluation. |
| CNN branch filter | Taha | agent/cnn-filter | ready for lead (uncommitted) | User-authorized scope: branchfilter.py, cnn_model.py, cnn_make_patches.py, cnn_train.py, eval_branchfilter.py, test_branchfilter.py; task/report plus README, STATUS, RESULTS, LEARNINGS and PRESENTATION_LOG. 58 tests passed; 200-image/split mining, one-epoch three/one-frame training and easy-video 150-frame eval passed on Mac arm64 CPU. Full training/Pi/Hailo pending. No commits or pushes. Protected ID-layer and shared interface files unchanged. |

| ID-recovery layer (sky tracker) | Taha | agent/id-layer | done; follow-up ready for lead review | Scope: skytrack, eval_idlayer, test_skytrack, PRESENTATION_LOG, STATUS, RESULTS, LEARNINGS, .agent/idlayer reports. Mac arm64 CPU practice: IDF1 0.743, MOTA 0.784, 2 IDSW, 9 IDs; extra 8 IDs/12 re-entries; 105 tests passed. ReentryTerm lifecycle and three shared knobs documented. Cache/stabilizer untouched. No commit. |

Lead (only one who merges): **Taha**

| ID-layer leave-one-video-out check | Taha | agent/id-layer | done; ready for lead review | User-authorized scope: scripts/loo_idlayer.py, .agent/loo_results.md; evaluator scoring imports only if needed; STATUS, RESULTS, LEARNINGS and presentation log. No tracker/stabilizer/test changes. 96 configs, 288 replays in 76.712 s; 105 tests passed; report .agent/loo_results.md; no commit. |
| ID-layer review + fixes + PR | Taha | agent/id-layer | PR open, awaiting review | 8 review bugs fixed; practice IDF1 0.721 / IDSW 4 / 9 IDs; LOO held-out 0.819; 142 tests. |
| Pi ID-layer benchmark + camera correction off by default | Almoez | task/pi-idlayer-bench | PR #18 open | Scope: scripts/bench_idlayer_gt.py, scripts/eval_idlayer.py (`--camera-correction`, default off), tests/test_skytrack.py, tasks/pi-idlayer-bench.md, STATUS, RESULTS, LEARNINGS, DECISIONS, PRESENTATION_LOG. Pi 5 CPU: CameraMotion 8.0–9.2 ms/frame, tracker 0.7–0.9 ms; perfect boxes IDF1 0.872 off vs 0.768 on; noisy detections off better 4/4 seeds on the Pi. skytrack.py and stabilize.py unchanged. |

CNN Colab notebook `notebooks/train_cnn_colab.ipynb` added; full mining/training/eval pending on Colab GPU; no training on Mac.

CNN follow-up 3 by Taha on `agent/cnn-filter` (ready for lead, uncommitted): quantized crop sides, global alignment, confidence cap, provenance/recrop and G/GG evaluation implemented. User-authorized scope includes `.agent/cnn-report3.md` and benchmark box-side options. Mac arm64 CPU: 84 tests passed; before/after 60/100/180 px benchmark, cached easy-video 150-frame B/G/GG/B1 evaluation and no-GT CLI passed. Protected ID-layer files unchanged; no commits/pushes. Full Fara validation and Pi timings pending.

CNN speed follow-up by Taha on `agent/cnn-filter` (ready for lead, uncommitted): optimized branchfilter crops/alignment; extended synthetic tests; added user-authorized `scripts/bench_branchfilter.py` and `.agent/cnn-report2.md`; updated task/README/RESULTS/LEARNINGS. Full suite: 67 passed. Three-frame patches improved substantially, but the Mac 0.15 ms/box target remains unmet; Pi budget unmeasured. Git pull blocked by sandbox access to parent worktree metadata.
