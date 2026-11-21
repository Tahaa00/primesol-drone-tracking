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
