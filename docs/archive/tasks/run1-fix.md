# Run1 HEF collapse diagnosis

Owner Tahaa00; task/run1-fix from task/run1-hailo.
Scope: compiler/runtime inspection and necessary fixes/tests, README and required records.
Run matched ONNX/Pi/x86 diagnosis first, then preprocessing/NMS, Pi raw output if needed, and quantization artifacts. No training or local compiling. If code fixed, run suite and all three Pi clips with defaults/cache, score, commit/push PR assigned Tahaa00. Report externally in report_c.md; practice scores are not blind.

Completed: 60 matched ONNX/Pi/reference frames isolate quantized confidence distortion before Python decode; no preprocessing/NMS contract error found. Compiler adds resolved class-head range constraint and regression coverage; 599 tests passed/7 skipped on Apple M3 Pro CPU. Three fresh full existing-HEF Pi caches score identically to PR41; Pi idle/unlocked. Fresh re-optimization/recompile remains necessary and was not run here. Range-only recovery is unmeasured; exact next command and evidence: docs/archive/RUN1_HEF_DIAGNOSIS.md. Scope includes that report and scripts/hailo/README.md.

Continuation D: train-only paired score calibration with optional detector/CLI JSON, fitter/capture utilities/tests and offline/live practice evaluation; separate private-repo-safe range01 notebook. Two commits requested, PR42; tracker source/defaults excluded. Required README/STATUS/RESULTS/LEARNINGS/presentation updates authorized.

Score remap complete: 500 train images/555 pairs, pooled IDF1 .809999/MOTA .805007,6 switches,14IDs,MOT F1 .896593,6/11 returns; actual Pi pooled76.263FPS with all3MOT bytes matching replay. Host601 passed/7 skipped. Default-off HEF-hash-bound config; no tracker changes.

Range01 notebook complete: private-repo compiler upload/checksum, original Drive inputs, fresh500-entry ONNX optimization with range-log checks, Drive/browser export. Eight cells parse/four log scenarios validated; Colab execution pending. Original notebook unchanged.
