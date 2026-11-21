"""Time and replay the ID-recovery layer (CameraMotion + SkyTracker) on ground-truth boxes.

Every gt.txt box is fed to the tracker as a detection (score 0.9), so detector errors are
excluded: the run measures the stabiliser and tracker cost per frame on this machine and
their ID behaviour on perfect boxes. No detector, torch or Hailo is needed.

python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt_nostab --no-stab --backfill
python scripts/baseline_eval.py --score-dir runs/idlayer_gt_nostab --videos <practice-root>

--no-stab replaces CameraMotion with the identity transform (camera correction off).
Writes one six-column MOT file per video and summary.json (per-stage timings).
"""
import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.evaluation import discover_videos  # noqa: E402
from primesol.skytrack import SkyTracker, TrackerConfig  # noqa: E402
from primesol.stabilize import CameraMotion  # noqa: E402

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def hardware():
    model = Path("/proc/device-tree/model")
    return model.read_text().strip("\x00") if model.exists() else platform.platform()


def timing(seconds):
    ms = np.asarray(seconds) * 1000
    return {"mean_ms": round(float(ms.mean()), 3), "p95_ms": round(float(np.percentile(ms, 95)), 3),
            "max_ms": round(float(ms.max()), 3)}


def gt_boxes(path, score):
    boxes = defaultdict(list)
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        frame, left, top, width, height = int(row[0]), *row[2:6]
        boxes[frame].append((left, top, left + width, top + height, score))
    return boxes


def run(name, video, gt, args, out):
    boxes = gt_boxes(gt, args.score)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera = None if args.no_stab else CameraMotion(fps=fps)
    tracker = SkyTracker(fps, width, height, TrackerConfig(backfill=args.backfill))
    decode, stabilise, track, lines, blind_frames, frame = [], [], [], [], 0, 0
    while True:
        t0 = time.perf_counter()
        ok, image = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        frame += 1
        dets = np.array(boxes.get(frame, []), dtype=float).reshape(-1, 5)
        if camera is None:
            transform, blind = IDENTITY, False
        else:
            transform, blind, _ = camera.update(image, det_boxes_xyxy=dets[:, :4] if len(dets) else None)
        t2 = time.perf_counter()
        tracks = tracker.step(dets, transform, blind)
        t3 = time.perf_counter()
        decode.append(t1 - t0)
        stabilise.append(t2 - t1)
        track.append(t3 - t2)
        blind_frames += bool(blind)
        lines.extend(line for t in tracks if (line := t.to_mot(img_w=width, img_h=height)))
    cap.release()
    (out / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    layer = np.asarray(stabilise) + np.asarray(track)
    return {"frames": frame, "blind_frames": blind_frames, "ids_created": tracker.ids_created,
            "reentries": tracker.reentries, "decode": timing(decode), "stabilise": timing(stabilise),
            "track": timing(track), "idlayer_fps_one_core": round(1 / float(layer.mean()), 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", required=True, help="Practice root with <video>/video.mp4 and gt/gt.txt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-stab", action="store_true", help="camera correction off (identity transform)")
    parser.add_argument("--backfill", action="store_true", help="TrackerConfig(backfill=True)")
    parser.add_argument("--score", type=float, default=0.9, help="detection score given to every gt box")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"hardware": hardware(), "python": platform.python_version(), "opencv": cv2.__version__,
               "camera_correction": not args.no_stab, "backfill": args.backfill, "videos": {}}
    for name, video, gt in discover_videos(args.videos):
        if gt is None:
            continue
        result = run(name, video, gt, args, out)
        summary["videos"][name] = result
        print(f"{name}: {result['frames']} frames | decode {result['decode']['mean_ms']} ms | "
              f"stabilise {result['stabilise']['mean_ms']} ms (p95 {result['stabilise']['p95_ms']}) | "
              f"track {result['track']['mean_ms']} ms | ID layer {result['idlayer_fps_one_core']} fps on one core | "
              f"IDs {result['ids_created']}, re-entries {result['reentries']}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
