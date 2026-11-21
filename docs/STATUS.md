# STATUS

Claim a task here **before** you start. One owner per task. Update when done or blocked.

| Task | Owner | Branch | State | Notes |
|---|---|---|---|---|
| T0 repo skeleton | Taha | main | done | |
| T1 dataset + Colab fine-tune YOLOv8s (and YOLO11s for option B) | Waleed | task/finetune | in progress (PR open) | YOLOv8s run on Colab A100 from `notebooks/train_yolo_colab_v3.ipynb` (merges Taha's `task/train-detector` trainer); explained in `docs/TRAINING.md`. YOLO11s not started. |
| T2 tracker tuning (BoT-SORT/ByteTrack) | | task/tracker | open | |
| T3 re-ID gallery for re-entry | | task/reid | open | |
| T4 MOT eval (IDF1, MOTA, IDsw) | | task/eval | open | |
| T5 offline demo fallback (video + cached tracks) | | task/demo-fallback | open | |
| T6 ONNX → Hailo-8 (.hef) export + FPS bench | | task/export | open | |
| Benchmark YOLOv8s vs YOLO11s on Hailo (FPS + mAP50 on held-out data) | | | open | Decides detector option A vs B |
| MOT / Hailo stack contracts | Taha | agent/fix-mot-hailo | in review (PR) | Scope: types, detector/tracker, run/export/eval scripts, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS, RESULTS, LEARNINGS. |
| MOT six-column default | Taha | agent/mot-6col | in review (PR) | Scope: types, run_tracker, eval_mot, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS. Exactly 6 columns, no confidence, no `--cols` flag. |
| Training notebook aspect/count fixes | Taha | agent/notebook-fixes | in review (PR) | Scope: notebooks/train_yolo_colab_v3.ipynb, docs/TRAINING.md, docs/LEARNINGS.md, STATUS, PRESENTATION_LOG. |

Lead (only one who merges): **Taha**
