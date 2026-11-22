# CNN branch filter

Owner: Taha. Branch: `agent/cnn-filter`. Requested by the lead; no commit or push.

Implement the three-frame 64x64 drone verifier after low-confidence YOLO. Runtime imports NumPy/OpenCV and optional ONNX Runtime. Preserve the shared types/evaluation contracts and all ID-layer-owned files.

Scope: `src/primesol/branchfilter.py`, `src/primesol/cnn_model.py`, `scripts/cnn_make_patches.py`, `scripts/cnn_train.py`, `scripts/eval_branchfilter.py`, `tests/test_branchfilter.py`, this task, `.agent/cnn-report.md`, `README.md`, `docs/archive/STATUS.md`, `docs/RESULTS.md`, `docs/LEARNINGS.md`, `PRESENTATION_LOG.md`.

Data isolation: use the existing Fara train/val recording split and its manifest. Practice videos are evaluation only. Choose the inclusive threshold retaining at least 98% of Fara val positives; any one-frame model gets its own Fara val threshold. No practice-video threshold tuning or per-video rules.

Acceptance: full pytest suite; mine 200 images per split; train one epoch and export static opset-11 batch-1/batch-16 ONNX plus balanced train calibration; evaluate the easy video for 150 frames, including a separately trained one-frame ablation. Keep large artifacts outside the repo. Full training, Pi measurements, Hailo compilation and quantized recall are lead follow-up work.

Speed follow-up: user additionally authorized `scripts/bench_branchfilter.py` and `.agent/cnn-report2.md`; optimize interior cropping and use 64/96-pixel local correlation while preserving the API, docstrings and ONNX contract. No commit. Completed synthetic verification and before/after CPU measurements are in RESULTS; the 0.15 ms/box target remains unmet on this Mac build and the Pi budget is unmeasured.

Follow-up 3 (speed + gating), user-authorized scope: the same runtime/mining/evaluation/tests/docs, benchmark and `.agent/cnn-report3.md` (max 8 lines). No commit; all protected ID-layer files remain excluded.

- Crop rule: `s=2*max(w,h); side=32 if s<48 else min(512,64*round(s/64))`. Python ties-to-even rounding applies. Resize 64/96-pixel patches/search windows with integer INTER_AREA shrink factors; use INTER_LINEAR for 32→64 and 48→96. Jitter centres ±15% and side ×0.8–1.3 before quantization, encoding the desired unrounded window as a half-sized box. Random texture/flat exclusion uses the actual quantized window.
- `make_patches(frames,boxes,prev_shift=None,align="local")`: global mode skips correlation, using the supplied camera motion or zero. `score(frames,boxes,conf=None,max_boxes=None,align="local",prev_shift=None)` passes alignment/motion through; the cap selects highest confidence (first input boxes without conf; stable ties), leaves unscored values NaN, and records `last_capped` when boxes were omitted.
- NPZ selections retain `box` (float32 N×4) and `src` (relative to the dataset root). `--recrop-from <old_out>` requires these fields and the same split manifest, preserves every non-X array and original selection stats, and recomputes only X using all split frames for temporal context. It copies YOLO caches for future reuse and requires no weights or detector execution. Pre-provenance outputs need one fresh mining run.
- Evaluation retains A/B/B1 and adds G/GG using B's identical frozen model-card threshold. G keeps YOLO≥0.5 directly and applies CNN only below 0.5; GG uses zero-shift global alignment. Gate 0.5 is a fixed design constant, never tuned on practice videos. B1 retains its separately trained model-card threshold. Every CNN rule caps eligible boxes at 20 by YOLO confidence; timing includes crops and all decoded frames, and cap-hit percent means frames with >20 eligible boxes. Score files retain all detections with NaN for bypassed/capped boxes; G/GG get separate files. No-GT removal/loss counts and percentages are null.
- Verify the supplied training Python's full pytest suite and identical before/after `bench_branchfilter.py --box-sides 60 100 180`; retain component timings, hardware and honest accuracy/Pi limitations in RESULTS and the short report.
