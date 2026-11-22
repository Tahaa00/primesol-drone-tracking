# Compile YOLOv8s for Hailo-8

Run on **x86 Linux with Python 3.10**, using the separately supplied DFC 3.34
wheel from Hailo's Developer Zone. Read and accept the vendor wheel's licence;
DFC is proprietary and is not a repository dependency. The existing Ultralytics
model/export stack uses AGPL-3.0. No model, data, or library is added here.

```bash
python3.10 -m venv .venv-dfc
source .venv-dfc/bin/activate
python -m pip install --upgrade pip
python -m pip install /path/to/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl
python -m pip install opencv-python 'numpy<2'
python scripts/hailo/compile_hef.py \
  --onnx weights/best.onnx --calib-dir data/train/images \
  --out-dir runs/hailo --hw-arch hailo8 --height 576 --width 1024 \
  --score-thr 0.05 --iou-thr 0.6 --max-det 50 --calib-size 500 \
  --opt-level 2 --compression 0
```

Replace the wheel path with the actual downloaded filename. Follow the wheel's
host/CUDA requirements for optimization level 2. For a CPU-only trial, use
`--opt-level 0 --fast-compile`; level 0 reduces optimization quality, and
`--fast-compile` skips the maximum compiler optimization directive.

Calibration loads up to 500 sorted JPG/JPEG files recursively, letterboxes to
1024×576 with padding 114, and keeps RGB uint8 NHWC values in 0–255. The inserted
normalization divides by 255. The default array needs about 844 MiB, in addition
to DFC's working memory. Fewer available images produce a warning; unreadable
selected images stop the run.

For translation debugging (no calibration required):

```bash
python scripts/hailo/compile_hef.py --onnx weights/best.onnx \
  --out-dir runs/hailo --dry-run
```

Outputs include parsed and quantized HARs, the translated HN JSON, generated NMS
JSON and ALLS script, and `runs/hailo/yolov8s_drone_576x1024.hef`.
Keep generated artifacts under `runs/` and do not commit them. Head names are
resolved from HN output producers by NHWC shape; ambiguous mappings stop before
optimization. Each step logs elapsed time and the final ALLS is printed. The actual loaded image count is explicitly forwarded as `model_optimization_config(calibration, batch_size=1, calibset_size=N)`; if fewer than requested images exist, N is that smaller count. Older runs omitted this command and the SDK consumed its default 64 entries.

**NMS limitation:** the script deliberately omits `engine`, selecting the DFC
default as requested. This is not a guarantee of on-chip NMS. The official
[Hailo YOLOv8s ALLS](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/alls/generic/yolov8s.alls)
explicitly uses `engine=cpu`; its HEF-integrated postprocessing runs on the host.
The dedicated Colab DFC 3.34 run explicitly confirmed that this default is **CPU** for YOLOv8. The script still fails if the SDK rejects its generated commands. A strict on-chip requirement needs a separately supported design; this run does not establish one. DFC ran on x86 Colab, never on the Mac or Pi.

API/schema references: Hailo's
[YOLOv8s NMS configuration](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/postprocess_config/yolov8s_nms_config.json)
and [HN editor](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/core/hn_editor/layer_splitter.py).
The generated NMS command uses the documented positional JSON path, rather than
assuming a `config_path=` keyword is accepted by the ALLS parser.

Current device state, missing artifacts, and exact continuation steps: [HANDOFF.md](HANDOFF.md).

## Dedicated Colab CPU runtime

The user authorized the available DFC 3.34 wheel. Keep the CNN notebook's GPU
runtime separate. [run_compile_colab.py](run_compile_colab.py) verifies x86 Linux,
reassembles the supplied wheel from six sub-100-MiB chunks, checks its SHA256,
creates an isolated Python 3.10 environment with uv, installs DFC plus compatible
OpenCV, verifies 500 train-only calibration JPEGs, and compiles with CPU
optimization level 0 and fast compilation. This is a deployment trial; validate
accuracy before adopting reduced optimization quality.

[../../notebooks/compile_hailo_334_cpu.ipynb](../../notebooks/compile_hailo_334_cpu.ipynb)
contains the authenticated Drive API bootstrap (enter the approved compiler folder ID). [run_compile_api.py](run_compile_api.py) downloads only the compiler inputs, verifies size/MD5 and driver SHA256, and selects direct persistence when DriveFS is mounted; otherwise it syncs logs/checkpoints every 20 seconds and on exit, including compile failures. Prepared inputs live in the user's existing
`MyDrive/primesol/hailo_compile` folder. Outputs and bootstrap logs persist under
its `runs/` subfolder. A new runtime uses Python 3.13 by default; DFC runs only
inside the separately created Python 3.10 environment.

Do not assume DFC 3.34 requires a Pi upgrade: compile first, then inspect/test the
HEF with installed HailoRT 4.23. [Hailo's compatibility reply](https://community.hailo.ai/t/download-problem/19749)
pairs 3.34 with 4.24; this specific generated HEF subsequently parsed and ran on installed 4.23. Other artifacts need their own validation. The [4.23 HEF parser](https://github.com/hailo-ai/hailort/blob/v4.23.0/hailort/libhailort/src/hef/hef.cpp#L565)
handles file-header versions 0–3. The DFC's internal platform HEF-version values
are not assumed to map directly to those header numbers; no speculative override
or runtime upgrade is applied.

### Resume a quantized checkpoint

The first Colab attempt completed quantization in 218.11 seconds and saved its
211,087,360-byte quantized HAR, then DFC failed immediately because the minimal
runtime lacked the `USER` environment variable. The compiler and launchers now
initialize this required variable from the operating-system account. The
checkpoint and failed-attempt logs remain intact.

On the same Colab runtime, skip translation/calibration/quantization and run:

```bash
/content/dfc-venv/bin/python -u scripts/hailo/resume_compile_colab.py
```

[resume_compile_colab.py](resume_compile_colab.py) loads the existing quantized
HAR from the compiler folder's `runs/`, writes the HEF and its SHA256, and never
repeats optimization. Capture stdout/stderr to `runs/compile_resume.log`.

## Verified custom HEF

DFC 3.34 compilation and actual HailoRT 4.23 execution succeeded; no runtime
upgrade was required. The HEF uses file header version 2. Pi 5 + Hailo-8 full
benchmark with this 576×1024 single-class model, score 0.05 and placeholder
tracker measured **115.76 FPS** at inflight 4 (p50/p95 36.68/45.17 ms); inflight 2
measured **85.96 FPS** (33.02/37.38 ms). Both used 683 measured frames after
30 warmup, 1080p video and ffmpeg decode-scale. These are not full CNN/ID-recovery
numbers, and reduced-optimization quantized accuracy is still unmeasured.
Checksums, metadata, evidence paths and recovery history: [HANDOFF.md](HANDOFF.md).

## Corrected 500-entry calibration run

[run_cal500_colab.py](run_cal500_colab.py) reuses the original parsed HAR and
existing 500 train JPEGs in the same CPU Colab. It loads the corrected compiler
source (SHA checked), explicitly requests all 500 available entries and saves
separate `*_cal500` ALLS/config/checkpoint/HEF files. The known 64-entry HEF is
checked before and after and never overwritten. A failed compile can resume the
new quantized checkpoint without recalibrating. Confirm the SDK log actually
reports 500 entries before claiming a completed 500-entry run. This corrects
`--calib-size` semantics; no thresholds or tracker settings were fitted on practice.

Regression coverage: [../../tests/test_hailo_compile.py](../../tests/test_hailo_compile.py)
checks requested 500/available 3 forwards 3, and requested 2/available 3 forwards
2, through the CLI, real JPEG loading and generated SDK configuration.

## Completed 500-entry variant and paired evaluation

The explicit 500-entry run completed and produced
`yolov8s_drone_576x1024_cal500.hef` (SHA256
`91c091216b53c1a2ec0e67002b5db37e4f8e9ffc7039513c1decc70b192d426c`).
It runs on installed Pi HailoRT 4.23; the original 64-entry HEF is retained.
On all three complete practice clips with fixed camera-OFF async controls,
pooled IDF1 is **0.800330** versus **0.738428** for 64 entries; MOTA is
**0.749374** versus **0.753547**, with nine switches in both. Hard IDF1 improves,
medium worsens. This is a measured tradeoff, not a universal accuracy claim.
The new full pipeline measured **39.84 FPS including 720p radar encoding** on
medium; easy/hard headless runs measured **83.28/73.99 FPS**. See
[HANDOFF.md](HANDOFF.md) for exact controls, checksums, evidence and limits.

## Run1 confidence repair candidate

The compiler now constrains resolved sigmoid class heads to `[0,1]` before NMS, following Hailo’s few-class guidance. Keep RGB uint8 input and the single /255 normalization. This affects fresh optimization only, never an already quantized HAR or HEF. The exact controlled recompile command, measured evidence, source checksum and limits are in [RUN1_HEF_DIAGNOSIS.md](../../docs/archive/RUN1_HEF_DIAGNOSIS.md). The older run1 notebook pins pre-change compiler source; do not use it unchanged for this rebuild. Recovery has not been measured; retain cal500.

### Optional run1 detector score calibration (no recompile)

`--hef-score-calibration configs/run1_score_calibration.json` on `scripts/run_pipeline.py`
is explicit/default off and validates the HEF SHA256 before inference. It remaps
scores in the detector, in both synchronous and async modes, then applies the
requested detector cutoff; tracker source and defaults are unchanged. Native HEF
NMS still discards scores below its compiled .05 floor, which cannot be recovered.

For reproduction, use the same 500 **training calibration** JPEGs on host and Pi:

```bash
# Host (ONNX Runtime installed); Pi uses --hef instead, under its shared lock.
python scripts/hailo/capture_score_calibration.py --onnx best_576x1024.onnx --calib-dir calib --out onnx_calib.json
python scripts/hailo/capture_score_calibration.py --hef drone_run1_576x1024.hef --calib-dir calib --out hef_calib.json
python scripts/hailo/fit_score_calibration.py --hef-predictions hef_calib.json --onnx-predictions onnx_calib.json --hef drone_run1_576x1024.hef --out run1_score_calibration.json
```

The fitter matches boxes one-to-one at IoU >=.5, without GT, then minimizes score
squared error with `sigmoid(a*logit(HEFscore)+b)`, positive `a`. This fits ONNX score
parity, not a calibrated probability of correctness. Match selection and limited
low-score calibration support can bias extrapolation. Practice evaluation is not
blind. Measured results and limits are in `docs/RESULTS.md`.

### Private-repo range01 Colab notebook

Upload `notebooks/compile_hailo_334_run1_range01.ipynb` to Colab, select CPU
(accelerator None) + High-RAM, then Run all. At its first code cell upload the
committed `scripts/hailo/compile_hef.py`; the notebook checks SHA256
`b73cc92453c3f6a157e9104b6c4b0448fd9b1570677cdd6f6eaa2b504ae0b707`.
Approve the Drive mount. Existing compiler bundle/six wheel parts must already be
in `MyDrive/primesol/hailo_compile/`. ONNX/calib use the original Drive IDs and
checksums. Fresh ONNX optimization uses `runs/hailo/run1_range01`, opt0/compression0,
500 entries and the forced class range; completed calibration and the logged/saved
range command are asserted. No resume of the old quantized HAR. The notebook
preserves logs/HARs and `drone_run1_576x1024_range01.hef` in
`MyDrive/primesol/hailo_compile/run1_range01/`, and requests a browser download
(normally Downloads). Allow the browser download prompt. The old notebook is
unchanged; new HEF accuracy still needs Pi validation after Colab completes.
