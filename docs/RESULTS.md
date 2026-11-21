# RESULTS

Every number names its hardware. FPS is **end-to-end** (decode → detect → track → draw).

| Date | Run / config | Hardware | FPS e2e | mAP@50 | IDF1 | MOTA | ID switches | Notes |
|---|---|---|---|---|---|---|---|---|
| | planned YOLOv8s + ByteTrack, ONNX → Hailo-8 (.hef) | Raspberry Pi 5 + AI HAT+ (Hailo-8) | not measured | not measured | not measured | not measured | not measured | Device runtime integration and benchmark pending. |

- 2026-11-21: Compiler validation on Mac arm64, Python 3.10.20: 35 tests passed (repository tests plus 8 temporary compiler checks, including SDK stubs); syntax also checked with Python 3.14.6. No DFC execution, HEF validation, device FPS, mAP@50, IDF1, MOTA or ID-switch measurements. NMS default engine unverified.
| 2026-11-21 | Pi benchmark host validation: py_compile; 27 pytest checks passed; synthetic-video/fake-device pipeline smoke passed | Mac arm64, Python 3.13 (no Hailo device) | not measured | not measured | not measured | not measured | not measured | Includes 3 NumPy tracker tests; fake-device checks are correctness only, not Pi performance. ffmpeg binary unavailable locally. |
