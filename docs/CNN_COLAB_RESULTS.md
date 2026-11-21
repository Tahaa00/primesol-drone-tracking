# CNN Colab training and deployment checks

## Scope and data isolation

The CNN verifier trains in Colab, using the existing Fara recording-separated train/validation split. The practice videos are evaluation only. No detector retraining or Mac training was performed. The full mining run processed 19,231 training images and 3,521 validation images; the completed validation set contains 52,768 patches.

The three-frame model completed 20 epochs on an NVIDIA L4. Its checkpoint remains epoch 2, selected by the pre-existing criterion: maximum validation-negative rejection while retaining at least 98% of validation-positive patches, with AUC breaking ties. The operating threshold is frozen using Fara validation only. No practice-video threshold or per-video rule was selected.

## Three-frame model

Hardware/runtime: NVIDIA L4 Colab; PyTorch 2.14.1+cu130, OpenCV 4.14.0, ONNX Runtime 1.32.0. The deployed verifier is CPU ONNX; CNN Hailo compilation and quantized CNN recall are unverified.

- Frozen threshold: **0.17765314877033234**.
- Validation-patch AUC: **0.9402533823354728**.
- Validation-positive recall: **0.9800636749545178**.
- Validation-negative rejection: **61.7495451788963%**.
- Hard-negative rejection: **34.4577095571979%**; texture: **78.15065681444992%**; flat: **88.16067653276956%**.
- Selected checkpoint: epoch **2**, unchanged after export recovery.

These are patch-validation metrics, not practice-video false-alarm removal or tracking scores.

Artifact SHA-256:

- `model.onnx`: `2140fcfdc8ca8bf728fa5c124cadbbc80447007f816b59e5f2adc18d49f5b4d2`.
- `model_batch16.onnx`: `f8c8fe130857d5f30fc1dc5b69b60723f305e8756f91d37c21204a003e1b7454`.
- `best.pt`: `8481dc226e4915ecda037dd532cccfa9e5b771ddedafaef76cbe8c6e459ac214`.
- Recovered `model_card.json`: `5c55f12a5334e47909194bc35142b156ec281a21933c79cfa8a9b5b4a5f60d68`.

Weights and large evaluation artifacts remain outside git, in the connected `primesol/cnn/runs/f3` folder. Both ONNX graphs pass the checker with static inputs `[1,3,64,64]` and `[16,3,64,64]`. The balanced training-only calibration array was verified as uint8 `[500,64,64,3]`.

## Export guard failure and recovery

The original export guard compared CPU OpenCV ONNX scores against the selected checkpoint's training-GPU scores. It failed with maximum probability difference **0.000843435525894165**, exceeding the existing **1e-4** guard. The checkpoint, original graphs and original error log were preserved; training was not repeated and the checkpoint was not reselected.

An export-only diagnosis used the exact same selected weights, augmentation-free Fara-validation row order and batch size 1024. On all 52,768 validation patches, maximum probability differences were:

- PyTorch CPU versus OpenCV CPU ONNX: **5.543231964111328e-6**.
- PyTorch CPU versus recomputed default CUDA: **0.0008434951305389404**.
- PyTorch CPU versus CUDA with IEEE precision: **2.0563602447509766e-6**.
- OpenCV versus recomputed default CUDA: **0.000843435525894165**, reproducing the original failure exactly.

A separate static batch-16 ONNX Runtime comparison covered 512 validation patches, including the largest CPU/OpenCV disagreements and a seeded general sample. Its maximum difference from PyTorch CPU was **2.562999725341797e-6**. The default cuDNN convolution precision was TF32; IEEE precision removed the large discrepancy in the measured comparison. GPU scores in this diagnosis were recomputed; the original training-time score array had not been persisted.

The **1e-4 safeguard was retained**, using a matching CPU PyTorch reference. The model weights and ONNX bytes did not change. The original Fara-validation threshold algorithm and numerical-margin rule were then applied to the CPU ONNX scores, and the completion card was written last. The trainer now evaluates the same selected checkpoint on CPU for this guard, records training-device/CPU drift separately and rejects non-finite scores.

PyTorch documents that floating-point results can differ across devices/backends and provides separate precision controls for convolutions and matrix multiplication. See [numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) and [PyTorch 2.14 CUDA precision controls](https://docs.pytorch.org/docs/2.14/notes/cuda.html).

## Cached detector-box evaluation

This independent Mac arm64 CPU evaluation reuses the existing complete `eval_branchfilter.py` 832-pixel detection caches for all three practice videos. It does not generate fresh detector predictions and is distinct from the legacy ID-layer caches that lacked a checkpoint hash. It measures boxes, not tracking identity or actual Pi throughput.

Each `dets_<sequence>.npz` manifest records `weights_sha256=7debfded389738715dabaa44f70172808c1088b3c70e8dcd5dd1923ded64a8ae`, matching the verified current detector checkpoint, with `conf=0.05`, `imgsz=832`, `class=0`, `complete=True`, and frame counts 511 / 713 / 1,375. The recorded source-video size and modification time match the supplied files. This is persisted cache-manifest evidence, not a new inference run or a cryptographic source-video hash; that provenance limit remains.

The existing evaluator's A rule admits YOLO confidence at least 0.1. Its fixed G rule admits confidence at least 0.05 with the frozen CNN threshold, while bypassing CNN for YOLO confidence at least 0.5. This admission difference matters:

- A: 3,233 true-positive boxes, 1,039 false-positive boxes, F1 **0.8219**.
- G: 3,253 true-positive boxes, 1,321 false-positive boxes, F1 **0.7964**.
- G removes **9.3359%** of the exact A false-positive boxes and loses **0.2474%** of the exact A true-positive boxes, but admits additional low-confidence detections, increasing the total false-positive count.

Therefore validation-patch rejection must not be presented as practice-video false-alarm improvement. No operating point was tuned on these results. The real Pi paired comparisons below retain exactly the same detector/tracker confidence settings between CNN off and on.

## Fresh Colab detector evaluation

After both trained models completed, the original notebook generated fresh YOLO detections on CUDA and scored CNNs on CPU across all three practice clips (2,599 frames). This is a separate experiment from the provided Mac caches above; neither observation replaces the other. Fresh CUDA detections have different counts from the older cached CPU stream.

- A: **3,230 TP / 1,020 FP / F1 0.8234544296**.
- Fixed three-frame G: **3,249 TP / 1,302 FP / F1 0.7976921188**.
- One-frame B1 at its own threshold: **3,257 TP / 1,427 FP / F1 0.7868100012**.

The same admission caveat applies: A uses YOLO confidence at least 0.1, while G/B1 can admit boxes at least 0.05. The experiment does not establish a tracking benefit. The independently repeated Mac-cache B1 result was **3,261 TP / 1,451 FP / F1 0.7851209823**, on that original cache stream.

Fresh Colab `results.json` SHA-256 is `ccdf1b9b98ee5db104ed9402e653411b873103d2c23477d6d4ce3bae160565ba`. All 17 cache/score/report artifacts were retrieved for verification. Final Drive sync completed at **2026-11-21 15:43:48 UTC**, reporting `running=False`, `error=None`, and 107 verified uploads/updates. Both model sets and the complete evaluation are backed up; no training on the Mac occurred.

## Paired Raspberry Pi evaluation

All six controlled CNN-on runs completed on Raspberry Pi 5 + Hailo-8: three practice clips for each of the two pre-existing detector HEFs, each paired with its corresponding independently rescored CNN-off output. The 64-entry and 500-entry HEFs remain separate experiments; CNN effect must not be inferred from switching HEFs.

Frozen controls: same source videos and staged pipeline, camera correction off, cloud off, OpenCV decoder, async depth 4, G bypass at 0.5, maximum 20 eligible CNN boxes, unchanged detector/tracker confidence semantics and the frozen Fara-validation model card. The paired outputs were independently scored through baseline_eval.py. With the 500-entry HEF, enabling F3 lowers pooled IDF1 from **0.8003300330 to 0.7302549966**, lowers hard-video IDF1 from **0.7609015189 to 0.6355140187**, and increases switches from **9 to 10**. False positives fall from 487 to 479, while misses increase from 405 to 414. With the 64-entry HEF, pooled IDF1 changes only from **0.7384275252 to 0.7405764967**, with switches also increasing from 9 to 10.

**Keep the global demo configuration on the 500-entry HEF with CNN off.** F3 remains an explicitly enabled experiment. A small false-positive reduction does not establish a tracking benefit. The separate [paired-Pi report](CNN_PI_AB.md) owns the complete per-video metrics, hardware hashes, timing and output evidence; this training/export report does not substitute the 832-pixel cached-box comparison for those real-hardware results. Three repeatedly evaluated practice clips do not establish generalization to unseen recordings.

## One-frame ablation and verification

The one-frame model completed its original 20-epoch L4 Colab run and selected epoch **6** by the same predeclared validation criterion. Its separate frozen Fara-validation threshold is **0.04738084226846695**, not the three-frame threshold.

- Validation AUC: **0.933798276895799**.
- Overall validation-positive recall: **0.980139478471801**.
- Validation-negative rejection: **54.553264604811%**; hard negatives **27.3324489924831%**.
- CPU-reference export error: **8.463859558105469e-6**, below the unchanged 1e-4 guard.
- Training-GPU/CPU drift recorded separately: **0.0005922317504882812**.
- Measured training/export run duration: **2102.6527204470012 seconds**.

The normal corrected trainer completed without export recovery or retraining. ONNX checks, static `[1,3,64,64]` and `[16,3,64,64]` inputs, frame-count validation and a repeated-current-frame inference smoke passed. The one-frame calibration is uint8 `[500,64,64,3]` with all three channels identical. At inference this ablation repeats the current grayscale frame in all three channels; supplying historical frames would change the experiment.

One-frame artifact SHA-256:

- `model.onnx`: `7f73232220296f58cd83592641dfad96a246f12c6a690bf112fbfc5f315104b9`.
- `model_batch16.onnx`: `9ab233bc66b3ecd948f9f6f2327cd140e2aaacaa21bef6686ff9b678ace0e5c0`.
- `best.pt`: `506985ae7a8278c3c65b2593be5c02c60ad02f7c93bf1f2dfc6d6b232618da77`.
- `model_card.json`: `71e42d6c784202771e7f2bd9e18e5fc434e797d601407bfd5b48f9de3a1d166a`.

Overall validation recall does not guarantee 98% recall on every recording group: one-frame sequence-patch recall is **0.9677685950413223**. Practice tracking comparisons remain separate from these patch metrics. The [separate F1 Pi report](CNN_F1_PI_AB.md) records all six controlled runs using current-frame repetition and this model's own threshold. With the 500-entry HEF, pooled IDF1 changes from **0.8003300330 to 0.8004401045**, solely alongside one fewer false-positive row (487 to 486); misses remain **405**, switches **9**, and predicted IDs **12**. The 64-entry HEF changes from **0.7384275252 to 0.7383552177**. This is no material stable-ID benefit, and the additional CNN CPU work reduces throughput. Retain the global CNN-off configuration; do not select a different setting per video.

The narrow trainer fix and fresh-runtime mining guard pass **413 tests, 4 skipped** on Mac arm64 CPU (5.06 s), including real random-network batch-1/batch-16 exports, simulated GPU score drift, rejection of a genuinely corrupted export, and non-finite score rejection. These tests evaluate/export untrained random networks and do not perform training.

## Fresh-session resume

The authorized Drive API helper restores completed F3 and F1 outputs using fixed local filenames, verifies download MD5 and ONNX/card hashes, and installs completion cards last. The notebook skips mining only after both completed model sets pass verification. Missing cards, changed ONNX bytes or missing required artifacts preserve the original full Fara train/validation mining path. The code archive contains the CPU-reference guard fix; its hash and the API-helper pin were refreshed for future sessions while the active one-frame runtime continued using its already loaded files.

A separate real Drive API restoration check downloaded both completed model sets into an isolated temporary directory: restored frames `[3,1]`, both completion checks passed, and the new sync object remained `running=False`. No training, upload, background thread or runtime source change was started; temporary copies were cleaned up. This supplements the mocked corruption/partial-set regression checks.

The paired hardware report uses the frozen staged pre-motion-history tracker. Newer current-main tracking changes are preserved in the repository but were not silently substituted into those paired runs.

Final documentation integration onto main `9ea743d` passed **432 tests, 6 skipped** in **6.24 seconds** on Mac arm64 CPU. The final commit changes reports only; training, model selection and runtime source are preserved.
