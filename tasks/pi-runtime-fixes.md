# Pi runtime correctness follow-up

Owner: Taha. Branch: task/pi-runtime-fixes. Base: task/pi-pipeline-async at 460c453.

Authorized scope: src/primesol/hailo_detect.py, src/primesol/video_stream.py,
tests/test_hailo_detect.py, tests/test_video_stream.py, scripts/pi/bench_pi.py
(one-line FFmpeg9 compatibility; lead-authorized scope extension), this task, README and
mandatory STATUS/RESULTS/LEARNINGS/PRESENTATION_LOG records.

Reproduce and fix failed async-wait handle retention before safe completion,
bounded decoder diagnostics and teardown, FFmpeg9 removed -vsync compatibility,
and decoder test assumptions about cross-version pixel identity. Preserve model
outputs, default inference/decoder behavior, ordering and six-column MOT. No Pi
access, model training, runtime installation or original PR-branch changes.

Acceptance: realistic fake async timeout/lifetime regressions; real FFmpeg
compatibility/pixel tests on available versions; large diagnostic/failure cleanup
checks; complete repository suite before commit. Root reviews/integrates; do not
merge PR23 or force-push another owner's branch.

Implementation: unsuccessful waits keep handles; a shared deadline and one abort
attempt precede a second fence. Unfenced detectors are strongly retained, and new
opens/streams are prohibited until a later successful close fences every job.
Primary errors retain cleanup notes. See README for timeout/native-SDK limits.
FFmpeg diagnostics use a bounded tail and interruptible reader; per-frame read
and process teardown have finite deadlines. Lossless BGR tests retain strict
pixel/ownership assertions separately from lossy decoder rounding tolerance.

Validation/results: 312 passed, 2 skipped on Darwin arm64/Python3.13 with
FFmpeg7.1 and9.0 independently. Targeted lifetime/decoder suite27passed;
all8 fake-device benchmark variants pass with FFmpeg9. Lead integration pending.
No Pi execution, dependency installation, training or model change in this task.
