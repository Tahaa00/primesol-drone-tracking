# STATUS

Claim a task here **before** you start. One owner per task. Update when done or blocked.

| Task | Owner | Branch | State | Notes |
|---|---|---|---|---|
| T0 repo skeleton | Taha | main | done | |
| T1 dataset + Colab fine-tune YOLOv8s (and YOLO11s for option B) | Waleed | task/finetune-v4 | in progress | YOLOv8s run on Colab A100 from `notebooks/train_yolo_colab_v4.ipynb` (merges Taha's `task/train-detector` trainer); explained in `docs/TRAINING.md`. YOLO11s not started. |
| T2 tracker tuning (BoT-SORT/ByteTrack) | | task/tracker | open | |
| T3 re-ID gallery for re-entry | | task/reid | open | |
| T4 MOT eval (IDF1, MOTA, IDsw) | | task/eval | open | |
| T5 offline demo fallback (video + cached tracks) | | task/demo-fallback | open | |
| T6 ONNX → Hailo-8 (.hef) export + FPS bench | | task/export | open | |
| Benchmark YOLOv8s vs YOLO11s on Hailo (FPS + mAP50 on held-out data) | | | open | Decides detector option A vs B |
| MOT / Hailo stack contracts | Taha | agent/fix-mot-hailo | in review (PR) | Scope: types, detector/tracker, run/export/eval scripts, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS, RESULTS, LEARNINGS. |
| MOT six-column default | Taha | agent/mot-6col | in review (PR) | Scope: types, run_tracker, eval_mot, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS. Exactly 6 columns, no confidence, no `--cols` flag. |
| Baseline weights evaluation | Taha | agent/baseline-eval | in review (PR) | Scope: scripts/baseline_eval.py, src/primesol/evaluation.py, tests/test_baseline_eval.py, README.md, PRESENTATION_LOG.md, tasks/baseline-eval.md, STATUS, RESULTS, LEARNINGS. User-authorized baseline evaluation. |
| Possibility cloud (P1) | Taha | agent/possibility-cloud | done (defect fixes) | Scope: new cloud module/adapter, PD-map cache script, synthetic tests, .agent/cloud-report.md, PRESENTATION_LOG.md. Defects reproduced and fixed; full suite passes; live ID-layer and Pi validation pending; no commit or push. Scope also includes tests and required LEARNINGS/RESULTS records. |

| ID-recovery layer (sky tracker) | Taha | agent/id-layer | done; follow-up ready for lead review | Scope: skytrack, eval_idlayer, test_skytrack, PRESENTATION_LOG, STATUS, RESULTS, LEARNINGS, .agent/idlayer reports. Mac arm64 CPU practice: IDF1 0.743, MOTA 0.784, 2 IDSW, 9 IDs; extra 8 IDs/12 re-entries; 105 tests passed. ReentryTerm lifecycle and three shared knobs documented. Cache/stabilizer untouched. No commit. |

Lead (only one who merges): **Taha**

| ID-layer leave-one-video-out check | Taha | agent/id-layer | done; ready for lead review | User-authorized scope: scripts/loo_idlayer.py, .agent/loo_results.md; evaluator scoring imports only if needed; STATUS, RESULTS, LEARNINGS and presentation log. No tracker/stabilizer/test changes. 96 configs, 288 replays in 76.712 s; 105 tests passed; report .agent/loo_results.md; no commit. |
| ID-layer review + fixes + PR | Taha | agent/id-layer | PR open, awaiting review | 8 review bugs fixed; practice IDF1 0.721 / IDSW 4 / 9 IDs; LOO held-out 0.819; 142 tests. |
