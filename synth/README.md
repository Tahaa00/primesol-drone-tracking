# Synthetic drone clips: how to use

The generator makes fake-but-realistic drone videos: real drone cut-outs are pasted onto real background clips and moved like real drones. Every clip comes with exact labels (where each drone is, per frame). We use them to train and test the detector and tracker on hard cases (fast motion, close passes, drones leaving and re-entering).

## Quick start (Windows)

1. Double-click `START_SYNTH.bat` in the repo root.
2. Choose **4** once. Type the folder with the practice clips (each sub-folder has `video.mp4` and `gt\gt.txt`) and the folder with the fara images (or press Enter to skip). Takes a few minutes. The paths are remembered in `synth\local_settings.txt` (not committed).
3. Choose **1**. Press Enter twice for the defaults (preset `fara_like`, 5 clips). Then choose **3** to check the labels.

Menu: 1 make clips, 2 live preview window (space = pause, n = step, q = quit), 3 check labels, 4 build assets, 5 quit.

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
- `stress`: harder: more drones, faster, more blur and shake.
- `n_drones`: many drones at once (1 to 10), to test ID stability.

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
| "No assets found" | Choose 4 in the menu once (needs the practice clips folder). |
| "Unknown preset" | Use one of the names listed in the message (`fara_like`, `stress`, `n_drones`). |
| ffmpeg missing | Not a problem: the clip is written with OpenCV instead (slower, bigger files). |
| Out of memory / PC freezes | Use fewer workers (`--workers 1` or 2) or fewer clips at once. |
| `check_labels` says PROBLEM | Read the reason on that line; delete the clip folder and make it again. |
