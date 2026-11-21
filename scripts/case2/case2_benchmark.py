"""Compare drone ID recovery on shared YOLO detections or saved MOT predictions."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from case2_events import BOX_COLUMNS, find_reentries, match_frames, score_reentries


IOU = 0.5
ULTRALYTICS_VERSION = "8.3.253"
TRACKER_CONFIG = Path("configs/botsort_drone.yaml")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def repo_revision(repo):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_cache(sequences, args, cache):
    import ultralytics
    from cache_detections import cache_sequence
    from primesol.evaluation import resolve_device

    device, hardware = resolve_device(args.device)
    model = ultralytics.YOLO(str(args.weights))
    if model.task != "detect" or set(model.names) != {0}:
        raise ValueError("Use a single-class drone detection checkpoint")
    manifest = {
        "checkpoint": args.weights.name,
        "checkpoint_sha256": sha256(args.weights),
        "imgsz": args.imgsz,
        "confidence": args.conf,
        "device": hardware,
        "ultralytics": ultralytics.__version__,
        "sources": {},
    }
    cache.mkdir()
    for name, video, _ in sequences:
        print(f"Caching YOLO detections for {name} on {hardware}", flush=True)
        video_hash = sha256(video)
        result = cache_sequence(
            name, video, "video", model, cache, imgsz=args.imgsz, conf=args.conf, device=device,
        )
        manifest["sources"][name] = {
            "video_sha256": video_hash,
            "cache_sha256": sha256(cache / f"{name}.npz"),
            "frames": result["n_frames"],
        }
    write_json(cache / "manifest.json", manifest)
    return manifest


def check_cache(sequences, cache):
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    for name, video, _ in sequences:
        path = cache / f"{name}.npz"
        if not path.is_file():
            raise ValueError(f"Missing detection cache: {path}")
        if manifest:
            source = manifest["sources"].get(name)
            if not source or source["video_sha256"] != sha256(video) or source["cache_sha256"] != sha256(path):
                raise ValueError(f"Cache or video hash differs from the manifest for {name}")
    return manifest


def replay_botsort(video, data, config, output):
    import cv2
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from primesol.types import Track

    if config.with_reid:
        raise ValueError("This cache does not contain appearance embeddings. Use the team BoT-SORT baseline config.")
    # Ultralytics 8.3.253 initializes its tracker at 30 FPS and calls update
    # on every decoded frame, including frames with zero detections.
    tracker = BOTSORT(args=config, frame_rate=30)
    width, height = int(data["width"]), int(data["height"])
    order = np.argsort(data["frame_index"], kind="stable")
    rows = np.column_stack((data["boxes"][order], data["scores"][order], np.zeros(len(order)))).astype(np.float32)
    boundaries = np.searchsorted(data["frame_index"][order], np.arange(1, len(data["frames"]) + 2))
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), data["fps"]):
            raise ValueError(f"Video is unreadable or its FPS differs from the cache: {video}")
        with output.open("w", encoding="utf-8") as handle:
            for index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (height, width):
                    raise ValueError(f"Video frame {index} does not match the cache: {video}")
                for row in tracker.update(Boxes(rows[start:stop], (height, width)), image):
                    x1, y1, x2, y2, identity, confidence, _, _ = row
                    track = Track(int(identity), index, (x1, y1, x2, y2), float(confidence))
                    line = track.to_mot(img_w=width, img_h=height)
                    if line is not None:
                        handle.write(line + "\n")
        if cap.read()[0]:
            raise ValueError(f"Video has more frames than its cache: {video}")
    finally:
        cap.release()


def replay_trackers(sequences, args, cache):
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from eval_idlayer import load_cache, replay_cache
    from primesol.skytrack import TrackerConfig

    config = IterableSimpleNamespace(**YAML.load(args.repo / TRACKER_CONFIG))
    if config.tracker_type != "botsort":
        raise ValueError(f"Expected a BoT-SORT tracker in {TRACKER_CONFIG}")
    modes = ("off", "on") if args.camera_correction == "both" else (args.camera_correction,)
    runs = {"BoT-SORT": args.out / "botsort"}
    runs.update({f"SkyTracker (camera {mode})": args.out / f"sky_camera_{mode}" for mode in modes})
    for directory in runs.values():
        directory.mkdir()
    for name, video, _ in sequences:
        source = cache / f"{name}.npz"
        print(f"Replaying the same saved detections for {name}", flush=True)
        replay_botsort(video, load_cache(source), config, runs["BoT-SORT"] / f"{name}.txt")
        for mode in modes:
            replay_cache(source, runs[f"SkyTracker (camera {mode})"] / f"{name}.txt",
                         TrackerConfig(), camera_correction=mode == "on")
    return runs


def validated_mot(path, load_mot):
    if not path.is_file():
        raise FileNotFoundError(f"Required MOT file missing: {path}")
    data = load_mot(path)
    for level in ("FrameId", "Id"):
        values = data.index.get_level_values(level).to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any((values < 1) | (values != np.floor(values))):
            raise ValueError(f"{path} contains invalid {level} values")
    boxes = data[BOX_COLUMNS].to_numpy(dtype=float)
    if data.index.has_duplicates or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= 0):
        raise ValueError(f"{path} contains duplicate frame/ID rows or invalid boxes")
    return data


def score_runs(sequences, runs, args, metadata):
    from primesol.evaluation import load_mot, mot_accumulator, score_sequences
    from primesol.mot_io import prediction_path

    truth = {name: validated_mot(gt, load_mot) for name, _, gt in sequences}
    events = {
        name: find_reentries(data, args.min_gap, args.before_window, args.return_window)
        for name, data in truth.items()
    }
    names = [name for name, _, _ in sequences]
    combined_rows = []
    for run, directory in runs.items():
        all_events, accumulators = [], []
        for name, _, gt in sequences:
            prediction = prediction_path(directory, name)
            data = validated_mot(prediction, load_mot)
            accumulators.append(mot_accumulator(gt, prediction, IOU))
            matches = match_frames(truth[name], data, IOU)
            all_events.extend({"run": run, "clip": name, **event} for event in score_reentries(events[name], matches))
        standard = score_sequences(accumulators, names)
        for name in [*names, "OVERALL"]:
            relevant = all_events if name == "OVERALL" else [event for event in all_events if event["clip"] == name]
            status = Counter(event["outcome"] for event in relevant)
            another_visible = [event for event in relevant if event["other_drone_visible"]]
            combined_rows.append({
                "run": run, "clip": name, **standard[name], "reentries": len(relevant),
                "same_id": status["same_id"], "outcomes": dict(status), "events": relevant,
                "reentries_with_other_visible": len(another_visible),
                "same_id_with_other_visible": sum(event["outcome"] == "same_id" for event in another_visible),
            })
    return combined_rows


def write_reports(out, metadata, rows):
    write_json(out / "results.json", {"metadata": metadata, "results": rows})
    events = [event for row in rows if row["clip"] == "OVERALL" for event in row["events"]]
    with (out / "reentry.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["run", "clip", "drone", "last_visible", "first_return", "before_start", "return_end",
                  "other_drone_visible", "gap_frames", "id_before", "id_on_return", "first_match",
                  "delay_frames", "id_used_by_another_drone", "outcome"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)
    detector = metadata.get("cache_manifest") or {}
    lines = [
        "# PrimeSol Case 2 benchmark", "",
        f"Mode — {metadata['mode']}. Hardware — {metadata['hardware']}.",
    ]
    if detector.get("detection_source"):
        lines.append(f"Detection source — {detector['detection_source']}.")
    elif detector.get("checkpoint_sha256"):
        lines.append(
            f"Checkpoint — `{detector['checkpoint']}` ({detector['checkpoint_sha256'][:12]}), "
            f"image size {detector['imgsz']}, confidence {detector['confidence']:.2f}."
        )
    lines.extend([
        f"Ground-truth visibility gaps use at least {metadata['min_gap']} missing frames and IoU ≥ {IOU}.",
        "Every labeled return counts. The first matching box must carry the original ID.",
        "End-to-end FPS is measured separately by the live pipeline.", "",
        "| Tracker | Video | Same ID on return | Detection F1 | IDF1 | MOTA | ID switches |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        recovery = f"{row['same_id']}/{row['reentries']}" if row["reentries"] else "n/a"
        metrics = [f"{row[key]:.3f}" if row[key] is not None else "n/a"
                   for key in ("detection_f1", "idf1", "mota")]
        lines.append(f"| {row['run']} | {row['clip']} | {recovery} | {' | '.join(metrics)} | {row['num_switches']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Case 2 results saved to {out / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="PrimeSol checkout with scripts/eval_idlayer.py")
    parser.add_argument("--videos", type=Path, required=True, help="Root of labelled sequence folders")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path, help="Create a shared cache from this single-class YOLO .pt")
    mode.add_argument("--cache-dir", type=Path, help="Replay an existing matching detection cache")
    mode.add_argument("--baseline-pred", type=Path, help="Score saved predictions without running a detector")
    parser.add_argument("--candidate-pred", type=Path, help="Candidate predictions paired with --baseline-pred")
    parser.add_argument("--prefix", default="", help="Evaluate folders starting with this name, e.g. synth_case2_")
    parser.add_argument("--camera-correction", choices=("off", "on", "both"), default="both")
    parser.add_argument("--device", default="auto", help="YOLO device when creating a new cache")
    parser.add_argument("--imgsz", type=int, default=832, help="YOLO inference size for a new cache")
    parser.add_argument("--conf", type=float, default=0.10, help="Shared YOLO confidence floor for a new cache")
    parser.add_argument("--min-gap", type=int, default=15, help="Minimum consecutive absent frames")
    parser.add_argument("--before-window", type=int, default=30)
    parser.add_argument("--return-window", type=int, default=60)
    args = parser.parse_args()

    for field in ("repo", "videos", "out", "weights", "cache_dir", "baseline_pred", "candidate_pred"):
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, path.resolve())
    if bool(args.baseline_pred) != bool(args.candidate_pred):
        parser.error("Provide both --baseline-pred and --candidate-pred in score-only mode")
    if min(args.imgsz, args.min_gap, args.before_window, args.return_window) < 1 or not 0 < args.conf <= 1:
        parser.error("Frame/size arguments must be positive and confidence must be in (0, 1]")
    if args.weights and (args.weights.suffix.lower() != ".pt" or not args.weights.is_file()):
        parser.error(f"Expected a local YOLO .pt checkpoint at {args.weights}")
    if not (args.repo / "src/primesol/evaluation.py").is_file():
        parser.error(f"Missing PrimeSol evaluation code in {args.repo}")
    sys.path[:0] = [str(args.repo / "src"), str(args.repo / "scripts")]
    from primesol.evaluation import discover_videos

    sequences = [entry for entry in discover_videos(args.videos) if entry[0].startswith(args.prefix)]
    if not sequences or any(gt is None for _, _, gt in sequences):
        parser.error("Expected at least one selected video and a gt.txt for every selected sequence")
    metadata = {
        "repo_revision": repo_revision(args.repo),
        "hardware": f"{platform.system()} {platform.processor() or platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "videos": [name for name, _, _ in sequences],
        "ground_truth_sha256": {name: sha256(gt) for name, _, gt in sequences},
        "prefix": args.prefix,
        "min_gap": args.min_gap,
        "before_window": args.before_window,
        "return_window": args.return_window,
        "iou": IOU,
    }
    if args.baseline_pred:
        args.out.mkdir(parents=True)
        metadata["mode"] = "saved predictions"
        runs = {"Baseline": args.baseline_pred, "Candidate": args.candidate_pred}
    else:
        import cv2
        import ultralytics

        if ultralytics.__version__ != ULTRALYTICS_VERSION:
            parser.error(f"Install ultralytics=={ULTRALYTICS_VERSION} for the verified BoT-SORT replay API")
        cache = args.cache_dir or args.out / "cache"
        manifest = check_cache(sequences, cache) if args.cache_dir else None
        args.out.mkdir(parents=True)
        if args.weights:
            manifest = build_cache(sequences, args, cache)
        metadata.update(
            mode="shared detection cache",
            cache_manifest=manifest,
            camera_correction=args.camera_correction,
            opencv=cv2.__version__,
            ultralytics=ultralytics.__version__,
            botsort_config_sha256=sha256(args.repo / TRACKER_CONFIG),
        )
        if manifest is None:
            print("External cache has no manifest. Report model and source lineage from the original run.", flush=True)
        runs = replay_trackers(sequences, args, cache)
    rows = score_runs(sequences, runs, args, metadata)
    write_reports(args.out, metadata, rows)


if __name__ == "__main__":
    main()
