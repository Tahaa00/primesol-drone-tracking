# Interim detector for tracking tests

`yolo26n_drone_b960.pt` is a small drone detector so the tracking work (case 2: drones leaving and re-entering the frame) can test with better boxes. The main YOLOv8s fine-tune is still running; this is not the final detector.

## Model card
- Ultralytics YOLO26n, one class `{0: 'drone'}` (works with `classes=[0]` in `run_pipeline.py`).
- Trained at imgsz 960, so pass `--imgsz 960`.
- File size 5.5 MB. sha256 `4ee85a468fc620ff51527daa1ac0f2b81db887cba77c34225154c28c0d9ad174`.
- Training (2026-11-21, laptop RTX 3050 Ti 4 GB, 5 epochs, batch 4): easy + medium practice clips (every 3rd frame), 852 fara images, 1250 Svanstrom drone frames (CC0), 250 hard negatives (birds, planes, helicopters, empty sky).
- Validation: the hard clip only, never trained on.
- Hard clip (held out): F1 0.810 at conf 0.20, precision 0.947, recall 0.708, 16 false alarms; 5.4 ms/frame on the laptop GPU at 960.
- With the older starter tracker: hard IDF1 0.580, 2 ID switches, recovery 3/8.
- Easy/medium were partly trained on (F1 0.986 / 0.952), so do not use them to judge the detector.
- Licence: Ultralytics AGPL-3.0.

## Verify the download
Windows PowerShell:
```
Get-FileHash weights/yolo26n_drone_b960.pt -Algorithm SHA256
```
macOS / Linux:
```
shasum -a 256 weights/yolo26n_drone_b960.pt
```
The result must match the sha256 above.

## Use it
Install:
```
pip install -r requirements.txt
```
One-command pipeline on a clip (tracks), then an annotated video drawn from the tracks:
```
python scripts/run_pipeline.py --source path/to/video.mp4 --weights weights/yolo26n_drone_b960.pt --imgsz 960 --out runs/demo/tracks.txt --device cuda:0
python scripts/render_mot_video.py --video path/to/video.mp4 --mot runs/demo/tracks.txt --out runs/demo/tracked.mp4
```
Detection caches, then the ID / recovery evaluation on the practice folder (the path the ID work uses):
```
python scripts/cache_detections.py --videos data/practice --weights weights/yolo26n_drone_b960.pt --imgsz 960 --out runs/cache_b960 --device cuda:0
python scripts/eval_idlayer.py --cache-dir runs/cache_b960 --videos data/practice --out runs/idlayer_b960
```
Practice folder layout: `data/practice/<clip>/video.mp4` plus `data/practice/<clip>/gt/gt.txt`.

Pick the device with `--device cuda:0` (NVIDIA; plain `cuda` crashes in `resolve_device`), `mps` (Apple silicon) or `cpu`. `cache_detections.py` defaults to `mps`, so always set it on other machines. The cache uses conf 0.05 by default; the F1 above was at conf 0.20.

## Measured with the team tracker
Laptop RTX 3050 Ti, 2026-11-21, the three practice clips, `eval_idlayer.py` with default settings (camera correction off):

| clip | IDF1 | MOTA | ID switches | fragments | precision | recall | IDs (pred/gt) |
|---|---|---|---|---|---|---|---|
| easy | 0.915 | 0.963 | 3 | 4 | 0.997 | 0.969 | 3/2 |
| medium | 0.975 | 0.951 | 0 | 4 | 0.993 | 0.957 | 2/2 |
| hard | 0.603 | 0.667 | 6 | 34 | 0.958 | 0.700 | 3/2 |
| overall | 0.764 | 0.795 | 9 | 42 | 0.977 | 0.817 | 8/6 |

- Overall detection F1 0.890; tracker replay 0.74 ms/frame (tracker only, not end to end).
- `run_pipeline.py` on the hard clip: 1375 frames, 3 predicted IDs, 8 re-entries, 11.0 fps end to end (CUDA detection + stabilization).
- Easy/medium were partly in the training data, so the hard clip is the honest number. The hard clip still makes 3 IDs for 2 drones: that is the case-2 (exit and re-entry) work.
- For comparison, the hard clip in `docs/RESULTS.md` (older detector, one-command pipeline): IDF1 0.520, MOTA 0.656. Not re-run here.
