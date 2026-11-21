# STATUS

Claim a task here **before** you start. One owner per task. Update when done or blocked.

Pi continuation (Taha, task/hailo-pi): inspecting existing device and compiler state; scope includes task/compiler/benchmark scripts, scripts/hailo/HANDOFF.md, and required workflow records. Pi checked over SSH before resuming: idle Hailo service, existing stock HEFs only. Another SSH user remains connected; coordinate before shutdown. DFC 3.33 wheel and custom compile handoff not found locally; no live compiler notebook or accessible Drive checkpoint found. Stock benchmark revalidated at 124.61 FPS; custom compilation is blocked on the DFC 3.33 wheel and x86 compiler session; existing ignored dataset ONNX exports were found and validated. Exact recovery steps: scripts/hailo/HANDOFF.md.

| Task | Owner | Branch | State | Notes |
|---|---|---|---|---|
| Pi benchmark + placeholder tracker | Taha | task/hailo-pi | done (device validation pending) | Scope: scripts/pi/bench_pi.py, src/primesol/simple_track.py, tests/test_simple_track.py, tasks/hailo-pi.md, .agent/report_bench.md; required STATUS, RESULTS, LEARNINGS, PRESENTATION_LOG and README updates. |
| Async Pi benchmark | Taha | task/hailo-pi | done (Pi sweep measured) | Scope: scripts/pi/bench_pi.py, tests/test_simple_track.py, .agent/report_async.md; STATUS, RESULTS, LEARNINGS, PRESENTATION_LOG and README records. |
| T0 repo skeleton | Taha | main | done | |
| T1 dataset + Colab fine-tune YOLOv8s (and YOLO11s for option B) | | task/finetune | open | |
| T2 tracker tuning (BoT-SORT/ByteTrack) | | task/tracker | open | |
| T3 re-ID gallery for re-entry | | task/reid | open | |
| T4 MOT eval (IDF1, MOTA, IDsw) | | task/eval | open | |
| T5 offline demo fallback (video + cached tracks) | | task/demo-fallback | open | |
| T6 ONNX → Hailo-8 (.hef) export + FPS bench | Taha | task/hailo-pi | in progress | Compiler ready: scripts/hailo/compile_hef.py, scripts/hailo/README.md, .agent/report_compile.md; STATUS, LEARNINGS, RESULTS, PRESENTATION_LOG and README records. Local checks passed; external DFC compilation and default NMS engine verification pending. |
| Benchmark YOLOv8s vs YOLO11s on Hailo (FPS + mAP50 on held-out data) | | | open | Decides detector option A vs B |
| MOT / Hailo stack contracts | Taha | agent/fix-mot-hailo | in review (PR) | Scope: types, detector/tracker, run/export/eval scripts, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS, RESULTS, LEARNINGS. |
| MOT six-column default | Taha | agent/mot-6col | in review (PR) | Scope: types, run_tracker, eval_mot, tests/test_mot_format.py, README, AGENTS, DECISIONS, STATUS. Exactly 6 columns, no confidence, no `--cols` flag. |

Lead (only one who merges): **Taha**
