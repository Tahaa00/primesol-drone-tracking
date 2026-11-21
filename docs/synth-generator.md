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

See `PRESENTATION_LOG.md` (newest entries) and the night report; numbers are filled in there as they are measured.

## Limits

- 2D paste: no new drone poses or lighting beyond the cut-outs; all drones share one blur/noise model.
- Realism benchmark: only 3 real clips (2 recordings), so distribution stats and the crop classifier are noisy.
- The pipeline's tracker is our `eval/tracker.py` (IoU + centre distance, N-ID rule), not BoT-SORT.
