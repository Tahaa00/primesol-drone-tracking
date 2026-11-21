# Hailo compile continuation — 2026-11-21

## Completed outcome

The custom detector compiled with DFC **3.34** and ran successfully on the Pi's
existing HailoRT/firmware **4.23.0**. No OS, driver or firmware upgrade was needed.
HEF: `yolov8s_drone_576x1024.hef`, **9,768,821 bytes**, SHA256
`916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f`.
Its file header is version **2**. `parse-hef` confirms HAILO8, single context,
UINT8 NHWC input 576×1024×3 and FLOAT32 NMS-by-class output (one class, max 50).
Actual inference and full benchmark completed without errors on runtime 4.23.

Dedicated x86 Colab CPU, DFC 3.34, Python 3.10.22: mapping 2m33s, kernel
compilation 54s; compile-only retry wall time **264.19 s** including HAR loading
and setup. It reused the successful quantized checkpoint without repeating
optimization. YOLOv8 NMS runs on CPU; CPU optimization level 0 used 64 entries
from the prepared 500 train images. Quantized detector accuracy remains unmeasured.

Pi 5 + Hailo-8, Python 3.13.5, ffmpeg decode-scale, 1080p practice clip,
score threshold 0.05, no drawing, placeholder SimpleTracker:

- Inflight 2: **85.96 FPS**, p50/p95/max **33.02/37.38/56.22 ms**.
- Inflight 4: **115.76 FPS**, p50/p95/max **36.68/45.17/52.25 ms**.
- Each full run: 683 measured frames after 30 warmup; 1,152 exact six-column MOT rows, no errors.
- Infer-only inflight 4: **128.95 FPS**, p50/p95 **30.92/30.94 ms**, 1,000 measured frames; excludes NMS conversion/tracking.

Raw JSON/MOT/log evidence is retained under ignored `runs/pi-custom334/`.
This benchmarks the custom detector plus placeholder tracker, not the complete
CNN/ID-recovery/cloud pipeline. The end-to-end worker owns the next real
SkyTracker adapter test. The Pi remains on for other connected users; coordinate
before shutdown. Keep both existing Drive `runs` folders until the lead reconciles
the duplicate created during the earlier mount recovery.

## Historical inspection and recovery notes

## Verified state

- Pi 5 + Hailo-8 is reachable over the existing SSH key. Firmware/HailoRT is 4.23.0.
- Before restarting anything, inspected running processes and model files: Hailo service idle; stock HEFs installed; no custom HEF, HAR or ONNX found under Pi home or temporary directories.
- No `hailo_compile/HANDOFF.md` exists in the inspected local project directories. No live compiler notebook was found in the browser. Accessible Drive searches for Hailo, HEF/HAR, DFC 3.33 and HANDOFF returned no matching artifacts.
- Local supplied wheel is **3.34.0**, now explicitly authorized by the user; the earlier **3.33** constraint is superseded. Existing drone ONNX exports were subsequently found in the ignored dataset run directory; both pass `onnx.checker`. Do not claim compilation succeeded until a HEF is produced and validated; no detector training is needed.
- Another SSH user and the desktop session are connected. Coordinate before shutting down; never power-cycle.

## Resume on x86 Linux / Colab

Keep training in Colab. Compilation also needs an x86 Linux DFC environment; the Pi and Mac are not supported compile hosts. Use the existing detector export described below and use the supplied DFC 3.34 wheel in a dedicated CPU Colab runtime. No detector retraining is needed.

The existing `fara_dataset/runs/v8s_mac/weights/best_576x1024.onnx` export has SHA256 `29f77838728df257784dbdea06bd059018be10e27e29eba985fb7507756f4428`: opset 11, input `images [1,3,576,1024]`, output `output0 [1,5,12096]`, metadata class `{0: drone}`, and all six expected head nodes. `best_736x1280.onnx` also passes ONNX checking with its matching static input/output dimensions. This validates graph structure, not DFC translation or detector accuracy. Existing filenames include historical training labels; no new training was started.

The supplied DFC 3.34 wheel is not a drop-in assumption: a [Hailo staff compatibility reply](https://community.hailo.ai/t/download-problem/19749) lists DFC 3.34 together with HailoRT 4.24 and Model Zoo 2.19. The initial cross-version uncertainty was subsequently resolved for this artifact: the generated header-2 HEF parses and executes on installed 4.23. Other artifacts still require their own validation; do not upgrade the working Pi runtime implicitly.

1. Check whether an existing compile process or saved quantized HAR exists before starting a duplicate. Preserve all compiler logs and checkpoints.
2. Follow [README.md](README.md) to install the wheel in a Python 3.10 environment. Keep the Colab tab open and the laptop awake.
3. Place the existing static single-class ONNX at `weights/best.onnx`, and train-split calibration JPEGs at `data/train/images`. Input must be `images`, shape `[1,3,576,1024]`, with the six exported YOLOv8 heads expected by the script. Practice/held-out videos are evaluation-only; never use them for calibration.
4. Verify translation before optimization:

```bash
python scripts/hailo/compile_hef.py --onnx weights/best.onnx \
  --out-dir runs/hailo --dry-run
```

5. Compile with the exact [README command](README.md), preserving `runs/hailo/` outside git. Expected artifact: `runs/hailo/yolov8s_drone_576x1024.hef`. A translated or quantized HAR alone is not a deployable HEF. The DFC 3.34 run confirms the default YOLOv8 NMS engine is CPU; the script fails rather than silently changing its commands.
6. Copy the HEF to the Pi, inspect it with `hailortcli parse-hef`, and confirm one image input and supported NMS output before running the benchmark. Coordinate with other device users first.

```bash
python3 scripts/pi/bench_pi.py --mode full \
  --hef runs/hailo/yolov8s_drone_576x1024.hef \
  --video clip.mp4 --decoder ffmpeg --decode-scale --inflight 2 \
  --frames 683 --warmup 30 --out runs/pi-custom/mot.txt \
  --json runs/pi-custom/results.json
```

Use a clip with at least 713 frames, or adjust the frame count consistently. Preserve the JSON, six-column MOT output and HEF checksum outside git. After all device users finish, shut down cleanly with the normal shutdown command.

## Revalidated fallback

Stock COCO `yolov8s_h8.hef`, 640×640, placeholder tracker, 1080p clip on Pi 5 + Hailo-8, Python 3.13.5, 683 measured frames after 30 warmup: **124.61 FPS**, latency p50 **21.71 ms**, p95 **26.40 ms**, max **33.38 ms**, async inflight 2. Mean decode/resize/infer/postprocess/track: 1.971/0.739/13.212/0.587/0.555 ms. No errors; 637 MOT rows, each six columns. This does not measure the custom drone detector or full ID-recovery/CNN pipeline.

Local evidence is in ignored `runs/pi-continuation/stock-n2.json` and `stock-n2.mot.txt`. SHA256 of deployed benchmark/tracker matched this branch. Host validation on Mac arm64, Python 3.13: **44 passed, 4 skipped** (ffmpeg unavailable); benchmark, tracker and compiler syntax checks passed.

## Authorized 3.34 execution

A dedicated CPU Colab runtime is prepared. The approved compiler bundle,
`run_compile_colab.py`, and six DFC wheel chunks are uploaded to
`MyDrive/primesol/hailo_compile`. Driver and bundle integrity plus remote chunk
sizes are verified; the driver checks the reconstructed wheel's full SHA256
before installation. Use the [Colab notebook](../../notebooks/compile_hailo_334_cpu.ipynb)
authenticated API bootstrap, or the direct driver when DriveFS is mounted. Do not interrupt the separate CNN GPU run. Compilation status
and compatibility must be established from actual logs and Pi validation.

### Observed DFC 3.34 run

The isolated Python 3.10 environment installed and imported DFC 3.34 successfully
on the dedicated x86 CPU Colab. ONNX translation completed in 8.09 seconds and
saved a 44,974,080-byte parsed HAR. All six output heads matched the expected
shapes. Preparing 500 train JPEGs produced RGB uint8 `(500,576,1024,3)`,
884,736,000 bytes. The SDK explicitly logged that YOLOv8's default NMS engine is
**CPU**, resolving the previous default-engine uncertainty for this run. CPU
optimization level 0 selected **64 actual calibration entries** from that pool;
the 500 prepared inputs must not be described as 500 consumed entries.

An earlier DriveFS mount eventually became available despite a reported
credential error. The initial API helper therefore created a duplicate `runs`
folder while the direct driver wrote the mounted path. Both copies are preserved;
one compiler process was confirmed. The updated helper detects mounted Drive
and avoids a second API watcher. Persistence checks passed for direct-mounted
operation (no API writes) and API fallback preserving logs/error evidence on a
simulated compiler exception. Compilation and Pi compatibility were subsequently verified as recorded in the completed outcome above.

### Quantized checkpoint and compile-only retry

Quantization completed in **218.11 s** and saved a **211,087,360-byte** quantized
HAR. HEF compilation then failed immediately with `KeyError: USER`: the Colab
runtime omitted an environment variable expected by DFC. Original checkpoints
and `failure.txt` are preserved. The compiler/launchers now initialize `USER`
from the operating-system account. Use [resume_compile_colab.py](resume_compile_colab.py)
with the existing Python 3.10 environment to compile the saved HAR directly;
do not repeat calibration or quantization. Save retry output in
`runs/compile_resume.log`. No Pi runtime change is implied by this fix.
