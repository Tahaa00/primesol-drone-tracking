# Synthetic drone clips: how to use

The generator makes fake-but-realistic drone videos: real drone cut-outs are pasted onto real background clips and moved like real drones. Every clip comes with exact labels (where each drone is, per frame). We use them to train and test the detector and tracker on hard cases (fast motion, close passes, drones leaving and re-entering).

## Quick start (Windows)

1. Double-click `START_SYNTH.bat` in the repo root.
2. Choose **6** once. Type the folder with the practice clips (each sub-folder has `video.mp4` and `gt\gt.txt`) and the folder with the fara images (or press Enter to skip). Takes a few minutes. The paths are remembered in `synth\local_settings.txt` (not committed).
3. Choose **7** once to download free background photos (see "Backgrounds" below).
4. Choose **1**. Press Enter for the defaults (preset `fara_like`, 5 clips, drone count from the preset). Then choose **4** to check the labels. Or choose **2** to make 8 watchable demo clips in one go (labels are checked automatically).

Menu: 1 make clips, 2 make demo clips, 3 live preview window (space = pause, n = step, q = quit), 4 check labels, 5 grade clips, 6 build assets, 7 download background photos, 8 quit.

## What you get

Output goes to `runs\synth\<preset>_<time>\`.

| File | What it is |
| --- | --- |
| `clips\<name>\clip.mp4` | the fake video (1920x1080) |
| `clips\<name>\gt.txt` | labels: `frame,id,left,top,width,height,1,1,1` (frames start at 1) |
| `clips\<name>\conditions.json` | the random settings used for this clip |
| `clips\<name>\preview\*.jpg` | 10 frames with the boxes drawn: look at these first |
| `labels_contact_sheet.jpg` | small grid of preview frames (made by choice 3) |
| `yolo\` | every 5th frame + labels as a YOLO training set, with `data.yaml` |

## Presets

- `fara_like`: looks like the Fara challenge footage (default).
- `moving_camera`: strong handheld shake, drones fly nearer and farther, mostly photo backgrounds.
- `demo`: 12-second clips that are nice to watch: 2 to 3 drones on `scene` backgrounds (below), strong shake, at least half the clips with a drone flying behind a tree or building.
- `stress`: harder: more drones, faster, more blur and shake.
- `n_drones`: many drones at once (1 to 10), to test ID stability.

## Make it shakier / closer

Any setting can be changed with `--set name=value` (add it to the command line):

```
python -m synth.generate --assets datasets\synth_assets --out runs\synth\shaky --preset moving_camera --clips 3 --set shake_px=25 --set roll_deg=2
python -m synth.generate --assets datasets\synth_assets --out runs\synth\closer --preset demo --clips 3 --set depth_change=1.0
python -m synth.generate --assets datasets\synth_assets --out runs\synth\three --preset demo --clips 3 --set n_drones=3
```

Useful settings: `shake_px`, `drift_px`, `roll_deg`, `pan_events_per_min`, `pan_px` (camera shake), `depth_change` (0 to 1: how much drones fly towards or away from the camera), `camera_move` (camera moves through a photo), `photo_category` (forest, city, mountains, overcast, sunset, snow), `n_drones` (a number like 3, or a range like `[2,3]`).

In the menu, "How many drones?" does the `n_drones` one for you.

## Grade your clips

Choose **5** after making clips. It scores every clip of the last output from 0 to 100 and opens `grades\report.html` (also `grades.csv`). The worst clips are on top, each with a strip of 6 drone crops (green box = label) and one sentence saying why it scored low (for example "drone edges show a bright halo", "drone much blurrier than real ones", "box jumps 3 times").

100 means "the same as the real practice clips". The grader measures the same numbers on the real clips first, and a score drops the further a synthetic clip is from the real ones. The real clips are graded too, each one against the other real clips only, so you can see what a good score looks like (measured on the 3 practice clips: `training_value` 68 to 90; single scores go as low as 30 for the hard clip, because 3 real clips are a small yardstick).

| Score | What it checks |
| --- | --- |
| looks_real | drone crops compared to real drone crops (shape, texture, colour), lowered when the drones are bigger in the picture than the real ones. DINOv2 needs a download, so it is not used |
| clean_edges | halo, hard edge or colour fringe around the drone |
| light_match | contrast, brightness and sharpness against real drones of the same size |
| difficulty | how well the trained detector finds the drone: 100 = as sure as on the real clips, lower when much easier or much harder (needs the venv Python and the `.pt` weights) |
| motion_consistency | does the picture inside the box move with the box; boxes that blink out |
| plausible_flight | jumps in position or size, wild acceleration (camera motion removed) |
| background | black borders around the picture; the detector firing on the background where there is no label (for example a photo that already shows a drone). Blurry or stretched backgrounds are NOT checked |
| tracker_stress | how hard for a tracker: crossings, camera shake, low contrast, drones leaving and coming back (100 = as hard as the hardest real clip) |

Two totals: `training_value` (is it good training data) and `tracker_stress_value` (is it a good tracker test). The first time, the menu asks once for the Python with torch + ultralytics and for the weights file, and remembers them in `synth\local_settings.txt`. Without them the detector score is skipped and the totals use the rest.

Command line: `python -m synth.grade_clips runs\synth\RUN --real PRACTICE_FOLDER --weights best.pt --out runs\synth\RUN\grades`.

## Scene mode (`background: scene`)

The `demo` preset uses it; any preset can with `--set background=scene` (or a `scene:` weight in `background`).
`close_share` defaults to 0 and is 0.5 in `demo`. It assigns a share of drones to short, slow foreground passes.
Each drone's `segment_frames` in `conditions.json` gives its inclusive 1-based frame range.
Each photo gets a metric scene (`synth/scene.py`: obstacles with distance and size in metres, cached in
`datasets/synth_assets/bg_photo_scene/`). Each drone has a wingspan of 0.3 to 0.6 m and a smooth 3D path in metres
(`synth/path3d.py`: `free`, `exit_return` or `pass_behind` a real obstacle). Pixel size, on-screen speed, haze and
blur all follow from the drone's distance; there is no `depth_change` knob. The drone is hidden pixel by pixel by every
obstacle that is nearer than it, so a branch covers only the part of the drone behind it. Phone camera effects
(`synth/camera_fx.py`): exposure blur, rolling shutter, sensor noise, sharpening, x264 at a phone-like CRF.

**Label rule (unchanged):** the box is the bounding box of the drone's *visible* sharp alpha (> 0.3) after occlusion.
No box when less than 30 % of the drone is visible (15 % once it is already labelled, so boxes do not flicker at an edge).

Extra files per clip: `topdown.png` (bird's-eye map: obstacles, drone paths, camera wedge), `scene_sheet.jpg` (the
photo's obstacles with distances), `scene_track.json` (per drone and frame: position, distance, visible share), and in
`conditions.json` the `hidden_intervals` per drone with the id of the obstacle that hid it.
Check a run with numbers: `python -m synth.check_scene runs\synth\<run>` (prints a FAIL list per clip).

## Backgrounds

Choose **7** in the menu once (or run `python -m synth.fetch_backgrounds --out datasets\synth_assets\bg_photo --per-category 5`). It downloads 35 photos from Wikimedia Commons, CC0 (public domain) only. The licence and link of every photo are in `datasets/synth_assets/bg_photo/SOURCES.md`. The photos are not committed to git.

## Command line (optional)

```
python -m synth.generate --assets datasets\synth_assets --out runs\synth\test --preset fara_like --clips 5 --workers 4 --seed 1
python -m synth.check_labels runs\synth\test
```

More background: `docs/synth-generator.md`.

## Common errors

| Message / symptom | Fix |
| --- | --- |
| "Python was not found" | Install Python 3.11 from python.org and tick "Add python.exe to PATH". |
| "Some Python packages are missing" | Run `pip install opencv-python numpy pyyaml`. |
| "No assets found" | Choose 6 in the menu once (needs the practice clips folder). |
| "Unknown preset" | Use one of the names listed in the message (`fara_like`, `moving_camera`, `demo`, `stress`, `n_drones`). |
| Commons says "429 Too Many Requests" | Wait a minute and run the download again. |
| ffmpeg missing | Not a problem: the clip is written with OpenCV instead (slower, bigger files). |
| Out of memory / PC freezes | Use fewer workers (`--workers 1` or 2) or fewer clips at once. |
| `check_labels` says PROBLEM | Read the reason on that line; delete the clip folder and make it again. |

## Still-picture baseline and recipe sheet

One table (`synth/presets/stills_baseline.csv`, opens in Excel) drives quick still pictures and the training videos.
Fill in a row, render, look at the scored sheet, change one cell, render again, compare.

```
python -m synth.stills --sheet synth/presets/stills_baseline.csv --assets DIR --real PRACTICE_CLIPS_DIR [--rows a,b] [--out runs/synth/stills/NAME] [--compare OLD_RUN]
python -m synth.recipe --sheet synth/presets/stills_baseline.csv --rows base_forest --videos [--pipeline 2d|3d|both] [--clips N] --out runs/synth/recipe/NAME [--dry-run]
```
`--assets` and `--real` can also come from the env vars `SYNTH_ASSETS` and `SYNTH_REAL_DIR`. A still run writes, per row,
`images/ labels/ meta/` (picture, YOLO label, json of the sampled values), `sheet.jpg` (synthetic frames with boxes and a
label strip next to 12 real frames with gt boxes), plus `scores.csv` and `index.html` (0-100 against the real frames;
`--compare` adds the score change against an earlier run). `recipe.json` records which row and seed made each video.

| Column | Meaning |
|---|---|
| `name` | Row name; also the clip-name prefix of the videos. |
| `environment` | Photo category: forest, city, mountains, sunset, snow, overcast. |
| `drones` | Number of drones per picture / clip. |
| `size_px` | Drone width in px as a range (`40-80`), or a distance in metres with an `m` (`30-60m`). |
| `path` | `free`, `behind_tree`, `exit_return`, `crossing`; join with `+` (`free+crossing`). `behind_tree` only uses photos with an obstacle a drone can hide behind. |
| `hazards` | `;` list of: `birds`, `plane`, `insects` (distractor negatives), `haze` (haze + glare + veil), `dusk` (dim, warm grade, plane strobe), `rain`, `shake`, `motion_blur`, `compression` (low JPEG quality), `noise` (high ISO). `none` for nothing. |
| `pictures` | How many stills per row. |
| `seed` | Same seed and same row give the same pictures. |
| `clips`, `seconds`, `fps`, `pipeline` | Optional, for videos only (defaults 4, 12, 30, `2d`); `pipeline` is `2d`, `3d` or `both`. |

Limits: the 2d video generator has no dusk colour grade, haze veil, ISO-noise or steered-crossing knob, and synth3d only
has `dusk`, `shake` and the sky/tree settings; `recipe.json` lists what each pipeline did not apply. The size score of a
row that asks for small drones is compared with the real practice drones and so is low by design.
