# Paste into ChatGPT or Claude

Help Team PrimeSol test Case 2 for the Fara hackathon. Run the benchmark with the files I provide, check the output, and tell me whether our new tracker keeps the correct drone ID after the drone leaves and comes back.

## Context

YOLO finds the boxes. BoT-SORT is our old tracking baseline. SkyTracker is the team's new tracker. It remembers lost tracks and tries to match each returning drone to its original ID using motion, size, and position. Our main question is whether this works when another drone looks the same.

The team merged the SkyTracker and live-pipeline work in `Tahaa00/primesol-drone-tracking`. The benchmark kit was checked against `main` at `5b23a4c`. Read `AGENTS.md` in the checkout. Use the kit's existing scripts for benchmarking. The cached evaluator defaults camera correction off, while the inspected live pipeline uses it. Run both camera settings so we can distinguish those results. The kit uses default SkyTracker with CNN and experimental cloud recovery disabled.

For the three-clip comparison, check the training split for each checkpoint and use only models trained without the practice clips. Marc's interim B960 checkpoint used easy and medium for training and is ineligible for that comparison. Waleed's longer A100 fine-tune is running separately. When his final `best.pt` is available, repeat the same benchmark with it and a new results folder. Use existing checkpoints and your local or already-approved compute. Our final hardware is a Raspberry Pi 5 with Hailo-8. Measure speed with the live Pi pipeline in a separate hardware run.

## Reference results

The kit was verified on all three practice videos with Waleed's quick-test YOLOv8s checkpoint (SHA-256 prefix `5777c531e532`, image size 832, confidence 0.10). On a Windows laptop with an Intel Core i5-1145G7, BoT-SORT retained **1/11** original IDs, SkyTracker with camera correction off retained **5/11**, and SkyTracker with camera correction on retained **6/11**. Their pooled IDF1 scores were 0.477, 0.684, and 0.728. In a separate eight-clip identical-drone synthetic test with labeled boxes supplied as detections, BoT-SORT retained **0/21** and SkyTracker with camera correction off retained **10/21**. Use these as reference runs. Report fresh results for each new checkpoint.

## Paths I will give you

- PrimeSol GitHub checkout: [PATH]
- Labeled practice videos folder: [PATH]
- Local single-class YOLO `.pt` checkpoint and its training-split record: [PATHS]
- Waleed's final `.pt` checkpoint, if complete: [PATH OR PENDING]
- Results directory: [PATH]

Check that each practice clip has its video and `gt/gt.txt`. Use the three labeled easy, medium, and hard videos. If a file is missing, name the exact item you need. If I also provide the team's synthetic identical-drone clips, run a separate check on those with `--prefix synth_case2_` and label it synthetic.

## Run

From the repo root, use an activated Python environment with the repo requirements and `ultralytics==8.3.253`. Replace the example paths.

```text
python scripts/case2/case2_benchmark.py --repo . --videos "/path/to/practice-videos" --weights "/path/to/eligible-checkpoint.pt" --out "/path/to/results/practice-case2"
```

One run caches YOLO's boxes once and feeds them to BoT-SORT and to SkyTracker with camera correction off and on. Keep image size, confidence cutoff, clips, and scoring windows fixed across checkpoints. Compare each SkyTracker result with the BoT-SORT result for that same checkpoint. Share the checkpoint hashes so another teammate can reproduce the comparison. Keep model files, videos, caches, and generated predictions outside version control.

## What to send back

1. A table with same-ID returns as a count out of all labeled returns, IDF1, ID switches, detection F1, and MOTA for each tracker. Show pooled results and the hard clip.
2. Two or three specific return frames where SkyTracker helped or failed. Use `reentry.csv` and explain whether it changed the ID, missed the return, lacked an ID before exit, or reused the ID for another drone.
3. The checkpoint hash, repo commit, hardware, and paths for `summary.md`, `reentry.csv`, and `results.json`. Explain any incomplete run or missing input.
4. A plain-English answer. Did the same drone get the same ID more often with SkyTracker, and which camera setting did better on the chosen videos? Qualify the result as practice or synthetic evidence. Report hardware FPS only with a measured live run.
