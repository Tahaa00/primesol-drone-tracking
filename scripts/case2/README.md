# PrimeSol Case 2 benchmark

Case 2 is about identity. If a drone leaves as ID 7 and comes back, its first correctly matched box should still say ID 7, even with a similar-looking drone on screen.

## What GitHub has now

- SkyTracker retains lost tracks and jointly assigns returning detections using motion, size, and position. The reported practice replay scored 0.721 IDF1 and 4 switches on the team's cached detections. That is a pooled tracking score. This kit also counts each labeled return. [SkyTracker PR](https://github.com/Tahaa00/primesol-drone-tracking/pull/13)
- The cached evaluator defaults camera correction off. The live pipeline on the inspected revision still uses camera correction. The kit runs both settings on the same boxes by default. [Camera correction PR](https://github.com/Tahaa00/primesol-drone-tracking/pull/18) · [Live pipeline](https://github.com/Tahaa00/primesol-drone-tracking/blob/5b23a4c/scripts/run_pipeline.py)
- The team has run a custom Hailo model with the complete SkyTracker pipeline on the Pi. The reported 17.776 FPS covers the 713-frame medium clip for that setup. The model choice and timing belong to that specific run. [Pi pipeline PR](https://github.com/Tahaa00/primesol-drone-tracking/pull/19)

Verified integration point: PrimeSol GitHub `main` at `5b23a4c`. Use a checkout containing `scripts/cache_detections.py` and `scripts/eval_idlayer.py`.

## Run it

1. Use Python 3.11 or newer. From the PrimeSol repo root, install the requirements in your Python environment with `python -m pip install -r requirements.txt ultralytics==8.3.253`.
2. Get the team's labeled practice videos. Each clip folder holds `video.mp4` and `gt/gt.txt`. Use a local single-class `.pt` checkpoint whose training data excluded all three practice clips. Marc's interim B960 detector used frames from easy and medium, so exclude that checkpoint from the pooled held-out comparison. [Model card](https://github.com/Tahaa00/primesol-drone-tracking/blob/87f4972e9d4456400008e859564dd341cd36076e/weights/README.md)
3. Run one command, replacing the example paths with yours.

```text
python scripts/case2/case2_benchmark.py --repo . --videos "/path/to/practice-videos" --weights "/path/to/eligible-checkpoint.pt" --out "/path/to/results/practice-case2"
```

The runner saves YOLO's detections once and gives the exact same boxes to BoT-SORT and SkyTracker. It writes `summary.md`, `results.json`, and `reentry.csv`, with one six-column prediction file per clip per tracker. The cache and its hashes are in `cache/`. Use `--cache-dir /path/to/cache` in place of `--weights` to repeat the tracker comparison without running YOLO again. `--device auto` selects MPS or CUDA where available and otherwise uses CPU. The shared detector settings default to image size 832 and confidence 0.10.

When Waleed's final `best.pt` is ready, repeat with that file and a fresh output directory. Compare the trackers within each checkpoint first. The prompt in [AI_PROMPT.md](AI_PROMPT.md) can guide a teammate through both runs.

## Read the results

- **Same ID on return** is the main Case 2 number. The event list comes from ground truth, using a gap of at least 15 missing frames by default. A one-to-one IoU match at 0.50 links boxes to known drones. The original ID is the most frequent matched ID in the last 30 visible frames, with ties resolved closest to the exit. The first match in the next 60 frames of continuous visibility must carry that ID. A missing pre-exit ID, missed return, changed ID, or reuse of that ID by a different labeled drone before the first match counts as a failed return. The CSV reports the frames, delay, and whether another labeled drone was visible when the drone returned.
- **IDF1, ID switches, and detection F1** come from the repo's existing scorer. Detection F1 scores the boxes each tracker emits. The practice clips are the real-video check. If you have the team's identical-cutout synthetic videos, run them separately using their folder as `--videos` and add `--prefix synth_case2_`. Their results measure controlled synthetic scenarios.
- **Pi FPS** comes from the live pipeline. For a Case 2 comparison of saved predictions, use `--baseline-pred /path/to/baseline-mot --candidate-pred /path/to/candidate-mot` in place of `--weights`. Supply `<clip>/detection.txt` for each selected clip. The scorer also reads archived `<clip>.txt` files. For a tracker-only claim, verify that both predictions used the same detector and inputs. Use the merged `scripts/run_pipeline.py --hef` path with the Pi for deployment timing.
