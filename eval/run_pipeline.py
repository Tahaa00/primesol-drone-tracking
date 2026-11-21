"""detector -> tracker -> submission txt -> metrics, for one or more clips."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eval.score import load_txt, score
from eval.tracker import SimpleTracker

COCO_DRONE = [4, 14, 33]  # airplane, bird, kite


def find_clip(path):
    """Return (name, video_path, gt_path or None)."""
    p = Path(path)
    if p.is_file():
        gt = p.with_name("gt.txt")
        return p.stem, p, (gt if gt.exists() else None)
    for vid in ("video.mp4", "clip.mp4"):
        if (p / vid).exists():
            gt = next((g for g in (p / "gt" / "gt.txt", p / "gt.txt") if g.exists()), None)
            return p.name, p / vid, gt
    raise FileNotFoundError(f"no video.mp4 / clip.mp4 in {p}")


def detect(video, weights, imgsz, conf, device, classes, every, max_frames):
    import cv2
    from ultralytics import YOLO  # lazy: tests do not need it

    model = YOLO(weights)
    cap = cv2.VideoCapture(str(video))
    rows, times, fidx, n_done = [], [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fidx += 1
        if (fidx - 1) % every:
            continue
        if max_frames and n_done >= max_frames:
            break
        n_done += 1
        t0 = time.perf_counter()
        kw = {"imgsz": imgsz, "conf": conf, "verbose": False}
        if device is not None:
            kw["device"] = device
        if classes:
            kw["classes"] = classes
        res = model.predict(frame, **kw)[0]
        times.append((time.perf_counter() - t0) * 1000)
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            cf = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, cf):
                rows.append([fidx, *b.tolist(), float(c)])
    cap.release()
    arr = np.array(rows, dtype=float).reshape(-1, 6)
    return arr, {"n_frames": n_done, "last_frame": fidx, "ms_per_frame": float(np.mean(times)) if times else None}


def run_clip(clip, args, out, gt_override=None):
    name, video, gt_path = find_clip(clip)
    if gt_override:
        gt_path = Path(gt_override)
    dets_f, meta_f = out / f"{name}_dets.npy", out / f"{name}_dets_meta.json"
    classes = COCO_DRONE if args.classes == "coco-drone" else None
    if args.reuse_dets and dets_f.exists() and meta_f.exists():
        dets = np.load(dets_f)
        meta = json.loads(meta_f.read_text())
    else:
        dets, meta = detect(video, args.weights, args.imgsz, args.conf, args.device, classes, args.every, args.max_frames)
        np.save(dets_f, dets)
        meta_f.write_text(json.dumps(meta))
    frames = list(range(1, meta["last_frame"] + 1, args.every))
    if args.max_frames:
        frames = frames[: args.max_frames]
    trk = SimpleTracker(max_drones=args.max_drones)
    by = {}
    for r in dets:
        by.setdefault(int(r[0]), []).append(r[1:6])
    lines = []
    for f in frames:
        d = np.array(by.get(f, []), dtype=float).reshape(-1, 5)
        for tid, x1, y1, x2, y2, c in trk.update(d, f):
            lines.append(f"{f},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f}")
    (out / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    metrics = {"clip": name, "n_frames": len(frames), "detector_ms_per_frame": meta.get("ms_per_frame"),
               "tracker": trk.settings(), "weights": Path(args.weights).name, "imgsz": args.imgsz,
               "det_conf": args.conf, "classes": args.classes, "every": args.every}
    if gt_path is not None:
        gt = load_txt(gt_path)
        if len(gt):  # score only on processed frames (--every / --max-frames)
            gt = gt[np.isin(gt[:, 0].astype(int), frames)]
        metrics.update(score(gt, load_txt(out / f"{name}.txt")))
    (out / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="append", required=True)
    ap.add_argument("--gt", default=None, help="override gt (single clip only)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-drones", default="auto")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--classes", choices=["all", "coco-drone"], default="all")
    ap.add_argument("--device", default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--reuse-dets", action="store_true")
    args = ap.parse_args(argv)
    args.max_drones = None if str(args.max_drones).lower() == "auto" else int(args.max_drones)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for c in args.clip:
        m = run_clip(c, args, out, args.gt if len(args.clip) == 1 else None)
        keys = ("clip", "n_frames", "detector_ms_per_frame", "f1", "idf1", "mota", "id_switches", "recovery_rate")
        summary.append({k: m.get(k) for k in keys})
        print(summary[-1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
