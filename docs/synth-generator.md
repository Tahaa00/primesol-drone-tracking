# Synthetic drone video generator + one eval pipeline

Goal: stress-test track and monitor (stable IDs, recovery after exits, crossings, 1–10 drones) with exact ground truth, build a failure map per condition, and test whether synthetic frames help the detector. Everything runs on a laptop CPU (generator) and GPU (YOLO), no 3D engine.

## How to run

```bash
# 1. assets (once): cut-outs + backgrounds with the real drones removed. Never pass the held-out clip.
python -m synth.prepare_assets --clips EASY_DIR HARD_DIR --images FARA_IMG_DIR --cache FARA_IMG_DIR/../.images_cache.json --out ASSETS
# 2. generate (presets: fara_like, stress, n_drones; any knob can be overridden)
python -m synth.generate --assets ASSETS --out OUT --preset fara_like --clips 20 --workers 5 --seed 1
python -m synth.generate --assets ASSETS --out OUT --preset n_drones --clips 1 --set n_drones=7 --preview   # window: space pause, n step, q quit
# 3. same pipeline for real and synthetic clips -> fara txt + metrics JSON
python -m eval.run_pipeline --clip REAL_OR_SYNTH_CLIP_DIR --weights best.pt --out RUN --imgsz 960 --conf 0.25 --max-drones 2   # or auto
python -m eval.failure_map --metrics-dir RUN --clips-root OUT        # F1 / IDF1 / recovery per knob value
python -m eval.realism --real REAL_DIRS... --synth OUT --out REALISM --split time
python -m eval.ghost --clips-root OUT --out GHOST                    # re-entry association: nearest vs N-ID vs ghost
# 4. training test
python -m synth.make_trainsets --clips EASY_DIR HARD_DIR --images ... --cache ... --synth OUT --val-clip MEDIUM_DIR --out DATA
```

Outputs per clip: `clip.mp4` (1920x1080, 30 fps, H.264), `gt.txt` (`frame,id,left,top,width,height,1,1,1`, frames from 1), `conditions.json` (all knob values), `preview/` (10 overlay frames). YOLO set: `yolo/images`, `yolo/labels`, `data.yaml`; class id 0 = drone (fara's labelled set uses 0; the MOT class column is 1).

## What the generator does

- **Backgrounds:** real practice clips with the labelled drones removed by filling each box from a neighbour frame (camera-motion aligned, brightness matched, feathered); inpainting only as fallback (100 % temporal fill on the easy clip, 85 % on the hard clip). The real handheld camera motion is estimated and applied to the pasted drones, so they move with the scene. Stills (fara images, drones painted out) are a minority "other scenes" option (15–30 %).
- **Drones:** cut-outs from real labelled frames (soft alpha = difference to an inpainted sky estimate; crops with textured backgrounds filtered out). Each drone lives in a virtual 3D box (X, Y, distance Z), max speed / acceleration, hover jitter, bank tilt; pinhole size px = f·0.36 m / Z with f = 1663 px (60° HFOV at 1920 px).
- **Look:** brightness/colour matched to the local sky (mostly luma, a little colour cast), haze with distance, optional camouflage, ±15° rotation and flips, motion blur along the image velocity, light alpha feather, noise matched to the background, one JPEG pass, occlusion behind trees/buildings (sky mask, smoothed over time, label hysteresis).
- **Events:** exits of 1–8 s with return under the same ID, crossings (pairs swap places), 1–10 drones, look-alike drones (same crop), birds (unlabelled distractors), rain/snow/fog overlays.

### Photo backgrounds: depth layers, occlusion, blending

- **Depth** (`synth/depth.py`, `python -m synth.depth --photos ASSETS/bg_photo`): per-pixel relative depth, sky = infinitely far. Backend order: precomputed Depth Anything V2 Small maps `ASSETS/bg_photo_depth/<stem>_depth.png` (never overwritten) → `transformers` + local model (`SYNTH_DEPTH_MODEL`, default `ASSETS/../models/depth-anything-v2-small-hf`) → colour/horizon fallback. Metres are a monotonic map: bottom row about 5 m, horizon about 400 m, sky = inf (`metres = 5 * 80**r`); model disparity uses `1/Z = 1/400 + (1/5 - 1/400) * disparity**0.5`.
- **Parallax:** each frame is ONE backward remap from an oversized crop. The displacement is computed in the output frame by a nearest-wins ray march over 12 depth layers, so a foreground edge carries its own pixels and disoccluded strips show the far layer (no holes, no stretched outlines). Depth is quantised into 8 rigid layers and grown into thin branches so trees do not bend. `camera_move` is capped at 70 px.
- **Occlusion:** every drone has a distance Z (m). Its alpha is multiplied by `clip((Z_scene - Z_drone)/softness + 0.5, 0, 1)` per pixel (softness = max(0.5 m, 12 % of Z)), looked up in the warped frame at the drone's position. Knob `pass_behind_prob` is per drone: a flagged drone is scripted to fly into a tree/building region that is nearer than 0.8 x its (possibly increased) distance, hover hidden for 0.5-1.3 s and come out elsewhere, same ID. `conditions.json` lists `hidden_runs` (id, frames) and `pass_behind_planned`.
- **Blending:** colour/brightness matched to the local background, haze towards the scene's own sky colour near the drone, blur matched to the photo's Laplacian sharpness, grain matched to the background, 0.7 px alpha feather, 1 px crop border removed, edge colours replaced by the interior colour (no pale or dark fringe).
- **Top edge:** drones are never placed or sent off the top edge (inside points keep >= 9 % of the height after shake; exits only left/right).

### Labels when hidden

The GT box is the bounding box of the sharp alpha (> 0.3) **after** occlusion, i.e. only the visible part. No box when the visible area is below 30 % of the drone's full area (15 % if it was labelled in the previous frame, so the label does not flicker at an occluder's edge). A drone that is hidden for a while therefore has a gap in `gt.txt` and returns with the same ID.

## Prior art (checked 2026-11-21; no outside code reused)

| Source | What we took | Code / licence (checked on GitHub) |
|---|---|---|
| Novikov et al., "On Synthetic Data from Diffusion Models for Improved Drone Detection" (the PDF linked as "Synthetic Data for Improving Drone Detection") | copy-paste of 315 cut-outs, ±15° rotation, flips, 30 % blurred, 0–4 drones per background; Table II: AP50 +2.3 to +6.5 points (YOLOv5 n–x) with real + synthetic | no code link in the paper |
| arXiv 2504.19347 (Drone-vs-Bird 2025 winner) | paste birds as hard negatives (our `birds` knob, unlabelled) | supplement page exists; licence UNVERIFIED |
| arXiv 2604.19999 | match brightness/colour to the local background before pasting | `amirzamanii/Context-Aware-UAV-Detection` has `scripts/copy_paste_aug.py` but **no licence** → idea only |
| arXiv 2111.12389 | mix real + a subset of synthetic, validate on real only | no synthetic-pipeline code found (an AI pass pointed to `obss/sahi`, which is a slicing library, MIT) |
| SimUAV (`mlcaepiee/SimUAV`) | reference look only (AirSim renders) | **no licence** on GitHub |
| arXiv 2106.10900 | occluders over trajectories (our occlusion knob) | no code found (AI pass pointed to a paper list repo) |
| moving-sprites / skytrack | procedural trajectories → exact MOT gt.txt | moving-sprites: **no licence** (an AI pass wrongly said Apache-2.0); skytrack: MIT, 0 stars, not used |

## Measured results

Hardware: laptop, RTX 3050 Ti 4 GB (YOLO), CPU for the generator. Detector yolo26n fine-tuned 8 epochs, 960 px, batch 4, conf 0.25. Tracker `eval/tracker.py`.

| test | real only | real + synthetic 1:1 |
|---|---|---|
| fold A, held-out medium clip, F1 (auto / N=2) | 0.946 / 0.944 | 0.933 / 0.935 |
| fold A, IDF1 (auto / N=2) | 0.634 / 0.944 | 0.625 / 0.656 |
| fold B, held-out hard clip (separate recording), F1 (auto / N=2) | 0.749 / 0.753 | 0.703 / 0.742 |
| fold B, precision / recall (N=2) | 0.90 / 0.65 | 0.75 / 0.74 |

Synthetic data did **not** improve F1 in either fold: it raised recall on the hard clip (0.65 → 0.74) but cost precision.

- Generation: 64–73 ms/frame wall with 3–4 workers (12–17 clips per run).
- Same pipeline on synthetic clips (real-only detector): fara_like 12 clips F1 0.937, IDF1 0.790 (real medium clip: F1 0.946). stress 6 clips F1 0.308 (fog clip 0.006, dark clips 0.07).
- Realism (12 fara_like vs 3 real clips, KS): box width 0.09, speed 0.08 (median 12.5 px/frame both), contrast 0.20, sharpness 0.29 (synthetic blurrier). Real-vs-fake crop classifier (time split): accuracy 0.55, AUC 0.54 (≈ chance).
- Ghost re-entry tracker (11 held-out synthetic clips, simulated detections): IDF1 0.892 vs 0.908 for nearest re-association, recovery 62 % vs 75 % → not adopted.

## Limits

- 2D paste: no new drone poses or lighting beyond the cut-outs; all drones share one blur/noise model.
- Realism benchmark: only 3 real clips (2 recordings), so distribution stats and the crop classifier are noisy.
- The pipeline's tracker is our `eval/tracker.py` (IoU + centre distance, N-ID rule), not BoT-SORT.
