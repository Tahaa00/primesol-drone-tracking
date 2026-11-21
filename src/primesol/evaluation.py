"""Reusable MOT scoring, sequence discovery and end-to-end baseline timing."""
import hashlib
import json
import math
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd
import yaml

from .mot_io import is_empty_frame, mot_rows, prediction_path
from .result_format import open_result, result_path, write_result_frame
from .types import Track

# Same compatibility shim and MOT loading convention as scripts/eval_mot.py.
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)


def load_mot(path, *, missing_ok=False):
    columns = ["FrameId", "Id", "X", "Y", "Width", "Height", "Confidence", "ClassId", "Visibility",
               "TimeGotFrame", "TimeAnswer"]
    rows, frames = [], set()
    if not missing_ok or Path(path).is_file():
        with Path(path).open(encoding="utf-8") as stream:
            for row in mot_rows(stream):
                frames.add(int(row[0]))
                if is_empty_frame(row):
                    continue
                if len(row) == 8:
                    rows.append((*row[:6], 1.0, None, None, *row[6:]))
                else:
                    confidence = row[6] if len(row) >= 7 else 1.0
                    if confidence >= -1:
                        class_id, visibility = row[7:] if len(row) == 9 else (None, None)
                        rows.append((*row[:6], confidence, class_id, visibility, None, None))
    data = pd.DataFrame(rows, columns=columns, dtype=float)
    data[["X", "Y"]] -= 1  # motmetrics' coordinate convention applies to both files.
    data = data.set_index(["FrameId", "Id"])
    data.attrs["reported_frames"] = sorted(frames)
    return data


def discover_videos(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Videos directory does not exist: {directory.name}")
    sequences = []
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():
            continue
        video = folder / "video.mp4"
        if not video.is_file():
            candidates = sorted(p for p in folder.iterdir() if p.is_file()
                                and p.suffix.lower() in {".mp4", ".avi", ".mov"}
                                and not p.name.lower().startswith("preview"))
            if not candidates:
                continue
            if len(candidates) != 1:
                raise ValueError(f"Ambiguous video files in {folder.name}")
            video = candidates[0]
        gt = next((p for p in (folder / "gt/gt.txt", folder / "gt.txt") if p.is_file()), None)
        sequences.append((folder.name, video, gt))
    return sequences


METRICS = ["idf1", "mota", "motp", "num_switches", "num_fragmentations",
           "num_false_positives", "num_misses", "precision", "recall",
           "num_unique_objects"]
COUNT_METRICS = {"num_switches", "num_fragmentations", "num_false_positives",
                 "num_misses", "num_unique_objects"}


def mot_accumulator(gt, pred, iou=0.5):
    return mm.utils.compare_to_groundtruth(load_mot(gt), load_mot(pred, missing_ok=True), "iou", distth=1 - iou)


def score_sequences(accumulators, names):
    if not accumulators:
        return {}
    summary = mm.metrics.create().compute_many(
        accumulators, names=names, metrics=METRICS, generate_overall=True)
    result = {}
    for name, row in summary.iterrows():
        values = {k: (None if not math.isfinite(float(row[k])) else
                      int(row[k]) if k in COUNT_METRICS else float(row[k])) for k in METRICS}
        p, r = values["precision"], values["recall"]
        values["detection_f1"] = 2 * p * r / (p + r) if p is not None and r is not None and p + r else 0.0
        result[name] = values
    return result


def timing_summary(durations):
    measured = durations[10:] if len(durations) > 10 else durations
    seconds = sum(measured)
    return {"timed_frames": len(measured), "seconds": seconds,
            "fps": len(measured) / seconds if seconds else 0.0,
            "ms_per_frame": 1000 * seconds / len(measured) if measured else 0.0}


def resolve_device(requested):
    import torch
    device = requested
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "0" if torch.cuda.is_available() else "cpu"
    if device == "mps":
        name = f"Apple MPS ({platform.processor() or platform.machine()})"
    elif device == "cpu":
        name = f"CPU ({platform.processor() or platform.machine()})"
    else:
        name = torch.cuda.get_device_name(int(device.removeprefix("cuda:").split(",")[0]))
    return device, name


def evaluate_video(video, prediction, args, device, *, annotated_path=None):
    import cv2
    import torch
    from ultralytics import YOLO

    model = YOLO(str(args.weights))  # New tracker state for every sequence.
    cap = cv2.VideoCapture(str(video))
    writer = None
    durations, ids = [], set()
    frame = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video.name}")
        width, height = (int(cap.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.save_video:
            if fps <= 0:
                raise ValueError("Video FPS is unavailable; cannot write annotated video")
            if annotated_path is None:
                annotated_path = prediction.with_name(prediction.stem + "_annotated.mp4")
            if annotated_path.resolve() in {video.resolve(), prediction.resolve()}:
                raise ValueError("Annotated video must have its own output path")
            writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise ValueError("Cannot open annotated video writer")
        with open_result(prediction) as output:
            while True:
                start = time.perf_counter()
                ok, image = cap.read()
                if not ok:
                    break
                got = time.time()
                frame += 1
                result = model.track(source=image, persist=True, tracker=args.tracker,
                                     imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0]
                boxes = result.boxes
                tracks = []
                if boxes is not None and boxes.id is not None:
                    tracks = [Track(int(identity), frame, xyxy, float(confidence))
                              for identity, xyxy, confidence in zip(
                                  boxes.id.cpu().numpy(), boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())]
                lines = []
                for track in tracks:
                    line = track.to_mot(img_w=width, img_h=height)
                    if line is not None:
                        lines.append(line)
                        ids.add(track.track_id)
                answer = time.time()
                write_result_frame(output, frame, lines, got, answer)
                output.flush()
                if device == "mps":
                    torch.mps.synchronize()
                elif device != "cpu":
                    torch.cuda.synchronize()
                durations.append(time.perf_counter() - start)
                if writer is not None:
                    image = image.copy()
                    for track in tracks:
                        x1, y1, x2, y2 = map(int, track.xyxy)
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(image, f"ID {track.track_id}", (x1, max(15, y1 - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    writer.write(image)
            if not frame:
                raise ValueError(f"No frames decoded from {video}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return {"frames": frame, "width": width, "height": height, "source_fps": fps,
            "source_frames": source_frames, "predicted_ids": len(ids), **timing_summary(durations)}


def markdown_table(rows):
    lines = ["| video | frames | WxH@fps | IDF1 | MOTA | IDSW | Frag | DetF1 | P | R | predIDs/gtIDs | FPS | ms/frame |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"
    for row in rows:
        metrics = row.get("metrics") or {}
        size = f'{row["width"]}x{row["height"]}@{row["source_fps"]:.2f}' if "width" in row else "-"
        cells = [row["video"], str(row["frames"]), size]
        cells += [fmt(metrics.get(k), 0 if k.startswith("num_") else 3) for k in
                  ("idf1", "mota", "num_switches", "num_fragmentations", "detection_f1", "precision", "recall")]
        cells += [f'{row["predicted_ids"]}/{metrics.get("num_unique_objects", "-")}' if metrics else "-",
                  fmt(row["fps"], 2), fmt(row["ms_per_frame"], 2)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_baseline(args):
    sequences = discover_videos(args.videos)
    if not sequences:
        raise ValueError("No video sequences found")
    score_dir = Path(args.score_dir) if getattr(args, "score_dir", None) else None
    if score_dir is not None and not score_dir.is_dir():
        raise ValueError(f"Score directory does not exist: {score_dir}")
    weights = Path(args.weights) if score_dir is None else None
    digest = hashlib.sha256()
    if weights is not None:
        with weights.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    out = Path(args.out) if args.out else Path("runs/baseline") / (f"score_{score_dir.name}" if score_dir is not None else f"{weights.stem}_{args.imgsz}")
    out.mkdir(parents=True, exist_ok=True)
    device, device_name = (None, "score only") if score_dir is not None else resolve_device(args.device)
    tracker_type = yaml.safe_load(Path(args.tracker).read_text())["tracker_type"]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    metadata = {"tracker": str(args.tracker), "tracker_type": tracker_type,
                "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "device": device_name,
                "device_argument": device, "git_commit": commit, "date": datetime.now(timezone.utc).isoformat(),
                "save_video": args.save_video,
                "timing": "Decode + inference + tracking + MOT write/flush; first 10 frames excluded unless <=10 frames; annotation/encoding excluded. Overall uses timed frames / timed seconds."}
    if score_dir is not None:
        metadata["score_dir"] = str(score_dir)
        metadata["timing"] = "Not measured: scoring saved predictions only."
    else:
        metadata.update(weights=weights.name, sha256=digest.hexdigest()[:12])
    rows, accumulators, names = [], [], []
    for name, video, gt in sequences:
        print(f"Evaluating {name} on {device_name}...", flush=True)
        if score_dir is not None:
            prediction = prediction_path(score_dir, name)
            pred = load_mot(prediction, missing_ok=True)
            truth = load_mot(gt) if gt is not None else pred
            frames = max(max(pred.attrs["reported_frames"], default=0), max(truth.attrs["reported_frames"], default=0))
            measurements = {"frames": int(frames), "predicted_ids": pred.index.get_level_values("Id").nunique(),
                            "timed_frames": 0, "seconds": 0, "fps": None, "ms_per_frame": None}
        else:
            prediction = result_path(video, out / name / "detection.txt" if args.out else None)
            measurements = evaluate_video(video, prediction, args, device, annotated_path=out / f"{name}_annotated.mp4")
        row = {"video": name, "prediction": str(prediction), "has_gt": gt is not None, **measurements}
        rows.append(row)
        if gt is not None:
            accumulators.append(mot_accumulator(gt, prediction, args.iou))
            names.append(name)
    scores = score_sequences(accumulators, names)
    for row in rows:
        row["metrics"] = scores.get(row["video"])
    seconds = sum(row["seconds"] for row in rows)
    timed_frames = sum(row["timed_frames"] for row in rows)
    overall = {"video": "OVERALL", "frames": sum(row["frames"] for row in rows),
               "timed_frames": timed_frames, "seconds": seconds,
               "fps": None if score_dir is not None else timed_frames / seconds if seconds else 0.0,
               "ms_per_frame": None if score_dir is not None else 1000 * seconds / timed_frames if timed_frames else 0.0,
               "predicted_ids": sum(row["predicted_ids"] for row in rows if row["has_gt"]),
               "metrics": scores.get("OVERALL")}
    table = markdown_table([*rows, overall])
    header = "\n".join(f"- **{key}:** {value}" for key, value in metadata.items())
    (out / "results.md").write_text("# Baseline evaluation\n\n" + header + "\n\n" + table + "\n")
    (out / "results.json").write_text(json.dumps({"metadata": metadata, "videos": rows, "overall": overall}, indent=2, allow_nan=False) + "\n")
    print(table)
    return rows, overall
