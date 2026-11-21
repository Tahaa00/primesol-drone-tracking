# Pi Hailo detector in the video pipeline

Owner: Taha. Branch: `task/pi-pipeline-async`, following the merged adapter PR19 on current main.

Scope: `src/primesol/hailo_detect.py`, `scripts/run_pipeline.py`,
`tests/test_hailo_detect.py`, `tests/test_pipeline.py`, `src/primesol/video_stream.py`,
`tests/test_video_stream.py`, this task, README and
required presentation/results/learnings/status records. No shared types or
existing tracker/stabilizer changes. No edits to the Pi compiler worktree.

Acceptance:
- `--hef` is mutually exclusive with YOLO weights and cached detections.
- Lazy HailoRT import; dynamically validate RGB NHWC shape and by-class NMS metadata.
- Preserve decoded confidence/class, reverse rounded letterboxing, then feed
  boxes/confidence to the existing CameraMotion/SkyTracker six-column path.
- Default CNN/cloud off; optional class selection is checked against HEF metadata.
- Release device/streams on partial initialization or inference failure; do not
  replace existing MOT output after a failed inference or substantial early EOF.
- Fake-backend tests before coordinated Pi hardware validation. Use the shared
  benchmark lock only after the compiler/benchmark owner clears access.

Limits: bounded ordered asynchronous inference by default, synchronous diagnostic
fallback; one RGB image input and one by-class NMS output,
no raw YOLO heads or segmentation. The HEF must match the installed runtime and
contain the intended trained detector; all classes are selected unless explicit
class indices are supplied. SkyTracker has no semantic class partition, so use
a drone HEF or select the intended class before tracking. HEF-baked NMS score
suppression cannot be reversed by the host threshold. No runtime upgrade, model
training or new model download is performed by this change.

Optimization acceptance: compare sync/async output bytes, preserve original
OpenCV decoding as default, validate ordered callback/buffer ownership and
shutdown, measure at least120s of repeated full-clip processing with thermal
samples, and verify720p recording leaves original six-column coordinates intact.
