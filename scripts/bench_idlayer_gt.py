"""Time and replay the ID-recovery layer (SkyTracker, optionally CameraMotion) on ground-truth boxes.

Every gt.txt box is fed to the tracker as a detection (score 0.9), so detector errors are
excluded: the run measures the stabiliser and tracker cost per frame on this machine and
their ID behaviour on perfect boxes. With --noise-seed the gt boxes are turned into
imperfect detections (jitter, misses, miss bursts, false alarms) to mimic a real detector.
No detector, torch or Hailo is needed.

python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt --backfill
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_gt_stab --camera-correction on --backfill
python scripts/bench_idlayer_gt.py --videos <practice-root> --out runs/idlayer_noisy0 --backfill --noise-seed 0
python scripts/baseline_eval.py --score-dir runs/idlayer_gt --videos <practice-root>

Camera correction is off by default (identity transform; docs/DECISIONS.md 2026-11-21).
Writes one six-column MOT file per video and summary.json (per-stage timings).
"""
import argparse
import json
import platform
import sys
import time
import zlib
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


def gt_boxes(path):
    boxes = defaultdict(list)
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        frame, gt_id, left, top, width, height = int(row[0]), int(row[1]), *row[2:6]
        boxes[frame].append((gt_id, left, top, left + width, top + height))
    return boxes


class DetectorNoise:
    """Turn gt boxes into imperfect detections: jitter, single misses, miss bursts, false alarms.

    One generator per video, seeded from --noise-seed and the video name, so runs with
    camera correction on and off see exactly the same detections.
    """

    def __init__(self, args, name, width, height):
        self.args, self.width, self.height = args, width, height
        self.rng = np.random.default_rng([args.noise_seed, zlib.crc32(name.encode())])
        self.burst = {}

    def __call__(self, boxes):
        a, rng, out = self.args, self.rng, []
        for gt_id, x1, y1, x2, y2 in boxes:
            if self.burst.get(gt_id, 0) > 0:
                self.burst[gt_id] -= 1
                continue
            if rng.random() < a.burst_rate:
                self.burst[gt_id] = int(rng.integers(5, 21))
                continue
            if rng.random() < a.miss:
                continue
            w, h = x2 - x1, y2 - y1
            side = max(w, h)
            cx = (x1 + x2) / 2 + rng.normal(0, a.jitter * side)
            cy = (y1 + y2) / 2 + rng.normal(0, a.jitter * side)
            w, h = w * np.exp(rng.normal(0, a.jitter)), h * np.exp(rng.normal(0, a.jitter))
            out.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, rng.uniform(0.3, 0.95)))
        for _ in range(rng.poisson(a.fp_rate)):
            side = rng.uniform(12, 80)
            x, y = rng.uniform(0, self.width - side), rng.uniform(0, self.height - side)
            out.append((x, y, x + side, y + side * rng.uniform(0.5, 1.0), rng.uniform(0.3, 0.75)))
        return out


def run(name, video, gt, args, out):
    boxes = gt_boxes(gt)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    noise = DetectorNoise(args, name, width, height) if args.noise_seed is not None else None
    camera = CameraMotion(fps=fps) if args.camera_correction == "on" else None
    tracker = SkyTracker(fps, width, height, TrackerConfig(backfill=args.backfill))
    decode, stabilise, track, lines, blind_frames, frame = [], [], [], [], 0, 0
    while True:
        t0 = time.perf_counter()
        ok, image = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        frame += 1
        frame_boxes = boxes.get(frame, [])
        if noise is not None:
            dets = np.array(noise(frame_boxes), dtype=float).reshape(-1, 5)
        else:
            dets = np.array([(*b[1:], args.score) for b in frame_boxes], dtype=float).reshape(-1, 5)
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
    parser.add_argument("--camera-correction", choices=("off", "on"), default="off",
                        help="off (default): identity transform; on: run CameraMotion every frame")
    parser.add_argument("--backfill", action="store_true", help="TrackerConfig(backfill=True)")
    parser.add_argument("--score", type=float, default=0.9, help="detection score given to every gt box")
    noise = parser.add_argument_group("simulated detector errors (off unless --noise-seed is given)")
    noise.add_argument("--noise-seed", type=int, help="seed; same seed = same detections in every run")
    noise.add_argument("--miss", type=float, default=0.15, help="chance a drone is missed in one frame")
    noise.add_argument("--burst-rate", type=float, default=0.01, help="chance per frame a 5-20 frame miss burst starts")
    noise.add_argument("--jitter", type=float, default=0.05, help="box position/size noise, fraction of box size")
    noise.add_argument("--fp-rate", type=float, default=0.1, help="mean false alarms per frame")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"hardware": hardware(), "python": platform.python_version(), "opencv": cv2.__version__,
               "camera_correction": args.camera_correction, "backfill": args.backfill,
               "noise": None if args.noise_seed is None else {k: getattr(args, k) for k in
                                                              ("noise_seed", "miss", "burst_rate", "jitter", "fp_rate")},
               "videos": {}}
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
