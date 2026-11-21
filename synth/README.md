# Synthetic drone clips: how to use

The generator makes fake-but-realistic drone videos: real drone cut-outs are pasted onto real background clips and moved like real drones. Every clip comes with exact labels (where each drone is, per frame). We use them to train and test the detector and tracker on hard cases (fast motion, close passes, drones leaving and re-entering).

## Quick start (Windows)

1. Double-click `START_SYNTH.bat` in the repo root.
2. Choose **5** once. Type the folder with the practice clips (each sub-folder has `video.mp4` and `gt\gt.txt`) and the folder with the fara images (or press Enter to skip). Takes a few minutes. The paths are remembered in `synth\local_settings.txt` (not committed).
3. Choose **6** once to download free background photos (see "Backgrounds" below).
4. Choose **1**. Press Enter for the defaults (preset `fara_like`, 5 clips, drone count from the preset). Then choose **4** to check the labels. Or choose **2** to make 8 watchable demo clips in one go (labels are checked automatically).

Menu: 1 make clips, 2 make demo clips, 3 live preview window (space = pause, n = step, q = quit), 4 check labels, 5 build assets, 6 download background photos, 7 quit.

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
- `demo`: 12-second clips that are nice to watch: 2 to 3 drones, forest / city / mountain photo backgrounds, strong shake, drones change distance.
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

## Backgrounds

Choose **6** in the menu once (or run `python -m synth.fetch_backgrounds --out datasets\synth_assets\bg_photo --per-category 5`). It downloads 35 photos from Wikimedia Commons, CC0 (public domain) only. The licence and link of every photo are in `datasets/synth_assets/bg_photo/SOURCES.md`. The photos are not committed to git.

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
| "No assets found" | Choose 5 in the menu once (needs the practice clips folder). |
| "Unknown preset" | Use one of the names listed in the message (`fara_like`, `moving_camera`, `demo`, `stress`, `n_drones`). |
| Commons says "429 Too Many Requests" | Wait a minute and run the download again. |
| ffmpeg missing | Not a problem: the clip is written with OpenCV instead (slower, bigger files). |
| Out of memory / PC freezes | Use fewer workers (`--workers 1` or 2) or fewer clips at once. |
| `check_labels` says PROBLEM | Read the reason on that line; delete the clip folder and make it again. |
