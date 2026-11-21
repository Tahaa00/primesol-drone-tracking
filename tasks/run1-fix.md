# Run1 HEF collapse diagnosis

Owner Tahaa00; task/run1-fix from task/run1-hailo.
Scope: compiler/runtime inspection and necessary fixes/tests, README and required records.
Run matched ONNX/Pi/x86 diagnosis first, then preprocessing/NMS, Pi raw output if needed, and quantization artifacts. No training or local compiling. If code fixed, run suite and all three Pi clips with defaults/cache, score, commit/push PR assigned Tahaa00. Report externally in report_c.md; practice scores are not blind.

Completed: 60 matched ONNX/Pi/reference frames isolate quantized confidence distortion before Python decode; no preprocessing/NMS contract error found. Compiler adds resolved class-head range constraint and regression coverage; 599 tests passed/7 skipped on Apple M3 Pro CPU. Three fresh full existing-HEF Pi caches score identically to PR41; Pi idle/unlocked. Fresh re-optimization/recompile remains necessary and was not run here. Range-only recovery is unmeasured; exact next command and evidence: docs/RUN1_HEF_DIAGNOSIS.md. Scope includes that report and scripts/hailo/README.md.
