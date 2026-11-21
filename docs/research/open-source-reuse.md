# Open-source code we can reuse (2026-11-21)

Scope: techniques and code for the 2D generator, camera effects, matte, and the tracker. Not repeated here: Kubric, BlenderProc, AirSim, SynDroneVision, Sim2Air, UAVGen, SDQM, Anti-UAV data, 3D assets and tree generators (see `synthetic-sims-and-games.md`, `sim2real-recipe.md`; the `oss-assets` session covers 3D models, worlds and real clips).

**Sources.** Gemini via agy (broad search, Websuche: yes) plus a Claude web search for challenge-winner code. Every kept repo: licence and last push read via `gh api repos/<o>/<r>` (2026-11-21); where GitHub said "none" or NOASSERTION I read the README or LICENSE file. ✱ = Gemini was wrong and is corrected. UNVERIFIED = not checked on the primary source. Nothing was downloaded or installed.

**Licence rule for us.** Reusing code means the licence must fit a public hackathon repo. MIT, BSD, Apache: copy with attribution. GPL/AGPL: read the idea, re-implement, do not copy. No licence file: all rights reserved, so idea only. Note: our own stack already depends on Ultralytics (AGPL-3.0, checked).

## Ranked top 5: take this now

1. **Real-ESRGAN / BSRGAN degradation code** (BSD-3 / Apache-2.0). Copy the sinc-ringing kernel and the randomised-order blur, noise, resize, JPEG chain into `synth/camera_fx.py`. Ringing around a tiny bright-sky drone is what our pipeline lacks. Effort: ~half a day.
2. **pymatting** (MIT, pushed 2026-09). `estimate_alpha_cf` plus `estimate_foreground_ml` run offline once per background photo in `synth/matte.py` to get a soft tree-vs-sky alpha and remove colour halos on drone sprites. Effort: 2 h. Needs a trimap from our sky key.
3. **BoT-SORT `gmc.py` + OC-SORT ideas** (both MIT). Camera-motion compensation for handheld pans, observation-centric momentum and recovery for erratic drones. Tune `track_low_thresh` low (0.05 to 0.1, Gemini's suggestion, UNVERIFIED on our clips) and use a centre-distance cost, because plain IoU is 0 when a tiny drone moves more than its own width. Effort: config test 1 h, code port 1 day.
4. **SAHI** (MIT, pushed 2026-11-01). Sliced inference and sliced evaluation for drones under 30 px; also a dataset slicer for training crops. Costs FPS (N tiles), so use it for evaluation and offline labelling first, not the live demo path. Effort: 2 h.
5. **clean-fid KID + dgm-eval DINOv2 KD** (both MIT). The "cheap gate" from `sim2real-recipe.md` §3: KID on drone crops between real and synthetic, DINOv2-small features fit 4 GB. Add a logistic-regression real-vs-fake probe on the same features (our own 20 lines; AUROC under ~0.65 is the target in the recipe). Effort: 3 h.

## Table

Licence and last commit are checked on GitHub unless marked. Effort: S under 3 h, M under 1 day, L more.

| Repo | Licence (checked) | Last commit | What we take | Fits in | Effort | Value |
|---|---|---|---|---|---|---|
| **Copy-paste / insertion** | | | | | | |
| debidatta/syndata-generation (Cut, Paste and Learn) | MIT | 2020-10 | Code: blend modes (Gaussian, Poisson `seamlessClone`, motion blur), distractor sampling. Old Python 2 era, port only the blend functions | `synth/generate.py` | S | Med |
| conradry/copy-paste-aug | MIT ✱ (Gemini "unsure") | 2021-10, archived | Idea: Simple Copy-Paste scale jitter and mask update on overlap | `synth/generate.py` | S | Low (we already paste) |
| RocketFlash/cap-augmentation | GPL-3.0 | 2026-05 | Idea only (alpha paste + auto box maths) | — | S | Low |
| albumentations (old repo) | MIT, **archived** | 2025-06 | Code: `MotionBlur`, `ImageCompression`, `RandomGamma` on drone patches. The maintained successor's licence is UNVERIFIED (not checked) | `synth/camera_fx.py` | S | Low (we have these) |
| ZhenglinZhou/Data-Augmentation-Zoo | none ✱ (Gemini "MIT unsure") | 2020-08 | Idea only: Kisantal small-object oversampling | `synth/generate.py` | S | Low |
| **Matting / sky** | | | | | | |
| pymatting/pymatting | MIT | 2026-09 | Code: closed-form + KNN matting, foreground estimation | `synth/matte.py` | S | **High** |
| MarcoForte/closed-form-matting | MIT | 2023-03 | Code: ~150-line reference if numba is a problem | `synth/matte.py` | S | Low (pymatting covers it) |
| wuhuikai/DeepGuidedFilter | none (no licence file) | 2020-03 | Idea only. Use OpenCV's `ximgproc.guidedFilter` instead (needs opencv-contrib; its licence UNVERIFIED) | `synth/matte.py` | S | Med |
| ZhengPeng7/BiRefNet | MIT | 2026-10 | Code/weights: better sky and foreground mask, but a model download (not approved), 4 GB tight | `synth/matte.py` | M | Med |
| jiupinjia/SkyAR | no LICENSE file; README says **CC-BY-NC-SA-4.0** | 2026-10 | Idea only: sky-matte + harmonisation recipe. Non-commercial and share-alike, do not copy | `synth/matte.py` | S | Low |
| **Camera realism** | | | | | | |
| xinntao/Real-ESRGAN | BSD-3-Clause | 2024-08 | Code: sinc/ringing kernel, second-order degradation | `synth/camera_fx.py` | S-M | **High** |
| cszn/BSRGAN | Apache-2.0 | 2024-04 | Code: `utils_blindsr.py` randomised degradation order | `synth/camera_fx.py` | S | **High** |
| timothybrooks/unprocessing | **no licence** ✱ (Gemini "Apache-2.0"), no licence text in README | 2022-07 | Idea only: sRGB → raw → shot/read noise → ISP, from the paper. Re-implement the ~100 lines of maths ourselves (we already have Poisson-Gaussian) | `synth/camera_fx.py` | M | Med |
| QiuJueqin/fast-openISP | none | 2023-06 | Idea only: ISP stages (demosaic, sharpening halo, chroma NR) | `synth/camera_fx.py` | M | Low |
| jd-13/rollingShutterSimulator | GPL-3.0 ✱ (Gemini "MIT unsure") | 2018-01 | Idea only. Rolling shutter is one line: shift row y by v·(y/H)·T | `synth/camera_fx.py` | S | Low |
| **3D (technique only; assets are the other session's)** | | | | | | |
| DIYer22/bpycv | MIT | 2025-08 | Code: exact boxes, depth and instance masks from `bpy` | `synth3d/` | S | Med |
| cheind/pytorch-blender | MIT | 2023-10 | Idea: camera projection to box helpers, domain-randomisation loop | `synth3d/` | S | Low |
| richardmarcus/synth-it-like-kitti | MIT | 2025-10 | Idea: how a published sim-to-real detection set is scripted | `synth3d/` | S | Low |
| jacobhenningsson95/SynMfg_Code | NOASSERTION (LICENSE file exists, text UNVERIFIED) | 2026-02 | Idea: randomise material, post-processing, distractors | `synth3d/` | S | Low |
| **Detection / tracking** | | | | | | |
| obss/sahi | MIT | 2026-11 | Code: sliced inference, dataset slicing | eval scripts, `scripts/run_tracker.py` (optional flag) | S | **High** |
| NirAharon/BoT-SORT | MIT | 2024-08 | Code: `gmc.py` (sparse flow + RANSAC affine) | `configs/botsort_drone.yaml`, `src/primesol/track.py` | S-M | **High** |
| noahcao/OC_SORT | MIT | 2026-04 | Code/idea: OC-momentum, OC-recovery | `src/primesol/track.py` | M | High |
| GerardMaggiolino/Deep-OC-SORT | MIT | 2023-05 | Idea: confidence-scaled appearance weight, CMC. Heavy re-ID, skip backbone | `src/primesol/reid.py` | M | Med |
| FoundationVision/ByteTrack | MIT | 2024-06 | Idea: two-stage association (keep low-confidence boxes alive); already in Ultralytics | tracker configs | S | Med |
| mikel-brostrom/boxmot | **AGPL-3.0** ✱ (Gemini "GPL-3.0"; README + LICENSE checked) | 2026-11 | Idea only: unified tracker benchmark loop. AGPL like Ultralytics, so do not vendor | tracker configs | S | Low |
| JonathonLuiten/TrackEval | MIT | 2024-07 | Code: HOTA/IDF1 reference; check against our `eval_mot.py` | `scripts/eval_mot.py` | S | Med |
| yjwong1999/IJCNN2025-DvB (top-3 Drone-vs-Bird 2025, WRN-YOLO) | **none** | 2026-08 | Idea only: its recipe and configs, once read. Contents not read, UNVERIFIED | detector training | M | Med |
| ucas-vg/Anti-UAV | MIT | 2022-03 | Code: baseline and evaluation protocol (state-accuracy) | `scripts/eval_mot.py` | S | Low |
| facias914/A-Simple-Detector-is-a-Strong-Tracker (1st, 4th Anti-UAV, arXiv 2505.04917) | none | 2025-06 | Idea only: detector plus frame dynamics for tiny targets; paper is the source. Method details UNVERIFIED | `src/primesol/track.py` | M | Med |
| vero1925/FocusTrack | none | 2025-04 | Idea only | — | L | Low |
| wish44165/YOLOv12-BoT-SORT-ReID | **AGPL-3.0** | 2026-10 | Idea only: multi-UAV BoT-SORT+ReID baseline configs | tracker configs | S | Low |
| wangdongdut/DUT-Anti-UAV | Apache-2.0 | 2023-10 | Data/eval pointer; the dataset terms are separate and UNVERIFIED | — | — | Low |
| **Quality metrics** | | | | | | |
| GaParmar/clean-fid | MIT | 2025-08 | Code: KID | new `eval/` gate script | S | **High** |
| layer6ai-labs/dgm-eval | MIT | 2025-03 | Code: DINOv2 FD / KD (use `dinov2_vits14`; weights are a download, not approved) | `eval/` | S-M | **High** |
| toshas/torch-fidelity | Apache-2.0 ✱ (Gemini gave a wrong owner; GitHub says NOASSERTION, LICENSE file is Apache-2.0) | 2026-10 | Code: KID CLI, alternative to clean-fid | `eval/` | S | Med |
| PeterWang512/CNNDetection | NOASSERTION; Gemini says BSD-2 (UNVERIFIED) | 2024-07 | Idea: real-vs-fake detector with blur/JPEG augmentation; our own probe on DINOv2 features is simpler | `eval/` | M | Low |

## Not usable as code

- Albumentations (old repo, archived): still MIT, but the maintained successor is UNVERIFIED.
- SkyAR (non-commercial), boxmot and YOLOv12-BoT-SORT-ReID (AGPL), rollingShutterSimulator and cap-augmentation (GPL), unprocessing, fast-openISP, DeepGuidedFilter, IJCNN2025-DvB, FocusTrack, the Anti-UAV 2025 winner (no licence): read the idea, write our own code.

## Gemini errors found (✱ summary)

- unprocessing: Gemini said Apache-2.0; no licence found.
- boxmot: Gemini said GPL-3.0; it is AGPL-3.0.
- conradry/copy-paste-aug: Gemini "unsure"; MIT.
- rollingShutterSimulator: Gemini "MIT (unsure)"; GPL-3.0.
- Data-Augmentation-Zoo and DeepGuidedFilter: Gemini "MIT"; no licence.
- torch-fidelity: Gemini's repo owner was wrong (`torch-fidelity/torch-fidelity` does not exist); the real owner is `toshas`.
- Not covered by the sections above: Gemini's 3D tree-generator rows (modular_tree fork, Sapling, Infinigen) were left to the other session and not checked.

## Honest limits

No code here was run. "What we take" for BoT-SORT/OC-SORT/SAHI is what the repos do, not a measured gain on our clips. Whether Ultralytics' own BoT-SORT already includes the same camera-motion compensation was not checked in this pass (UNVERIFIED). Every gain still has to be measured on the held-out clip and logged in `docs/RESULTS.md`.
