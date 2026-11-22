"""Replay NPZ detection/sky-transform caches; write six-column MOT and ID metrics.

No detection, video decoding, or stabilization runs here. Timing is tracker-only;
stabilizer latency is read from the cache, never included as end-to-end FPS.

Camera correction is OFF by default (docs/DECISIONS.md, 2026-11-21): the tracker gets
the identity transform and blind=False, and the cached T/blind are ignored. Use
--camera-correction on to replay the cached CameraMotion transforms.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.skytrack import SkyTracker, TrackerConfig


def load_cache(path):
    """Validate the shared cache contract before writing any predictions."""
    shapes = {"frames": (None,), "boxes": (None, 4), "scores": (None,),
              "frame_index": (None,), "T": (None, 2, 3), "blind": (None,),
              "width": (), "height": (), "n_frames": (), "fps": (), "stab_ms": (None,)}
    with np.load(path, allow_pickle=False) as archive:
        missing = set(shapes) - set(archive.files)
        if missing:
            raise ValueError(f"{path.name}: missing cache keys: {', '.join(sorted(missing))}")
        data = {k: archive[k] for k in shapes}
    for key, shape in shapes.items():
        a = data[key]
        if a.ndim != len(shape) or any(n is not None and n != a.shape[i] for i, n in enumerate(shape)):
            raise ValueError(f"{path.name}: invalid shape for {key}")
        if not np.issubdtype(a.dtype, np.number) and key != "blind":
            raise ValueError(f"{path.name}: {key} must be numeric")
        if not np.isfinite(a).all():
            raise ValueError(f"{path.name}: {key} contains nonfinite values")
    for key in ("frames", "frame_index", "width", "height", "n_frames"):
        if not np.issubdtype(data[key].dtype, np.integer):
            raise ValueError(f"{path.name}: {key} must have integer dtype")
    n, m = int(data["n_frames"]), len(data["boxes"])
    if n < 0 or int(data["width"]) <= 0 or int(data["height"]) <= 0 or float(data["fps"]) <= 0:
        raise ValueError(f"{path.name}: invalid video metadata")
    if not np.array_equal(data["frames"], np.arange(1, n + 1)):
        raise ValueError(f"{path.name}: frames must be consecutive, 1-based, length n_frames")
    if any(len(data[k]) != n for k in ("T", "blind", "stab_ms")):
        raise ValueError(f"{path.name}: per-frame arrays must have length n_frames")
    if len(data["scores"]) != m or len(data["frame_index"]) != m:
        raise ValueError(f"{path.name}: detection arrays must have equal lengths")
    if np.any((data["frame_index"] < 1) | (data["frame_index"] > n)):
        raise ValueError(f"{path.name}: frame_index outside frames")
    if data["blind"].dtype != np.bool_ or np.any(data["stab_ms"] < 0):
        raise ValueError(f"{path.name}: blind must be bool and stab_ms nonnegative")
    if np.any((data["scores"] < 0) | (data["scores"] > 1)):
        raise ValueError(f"{path.name}: scores outside [0,1]")
    if np.any(np.abs(np.linalg.det(data["T"][:, :, :2])) < 1e-12):
        raise ValueError(f"{path.name}: singular image-to-sky transform")
    return data


def latency(values):
    return {"mean_ms": float(np.mean(values)) if len(values) else 0.0,
            "p95_ms": float(np.percentile(values, 95)) if len(values) else 0.0}


IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def replay_cache(cache_path, prediction, cfg, camera_correction=False):
    data = load_cache(Path(cache_path))
    if not camera_correction:
        # Track in image coordinates: ignore cached camera transforms and blind flags.
        data["T"] = np.broadcast_to(IDENTITY, data["T"].shape)
        data["blind"] = np.zeros_like(data["blind"])
        data["stab_ms"] = np.zeros_like(data["stab_ms"])
    width, height = int(data["width"]), int(data["height"])
    tracker = SkyTracker(float(data["fps"]), width, height, cfg)
    # Group once, allowing unsorted detections without O(frames * detections) scans.
    order = np.argsort(data["frame_index"], kind="stable")
    frame_indices = data["frame_index"][order]
    detections = np.column_stack((data["boxes"][order], data["scores"][order]))
    boundaries = np.searchsorted(frame_indices, np.arange(1, len(data["frames"]) + 2))
    durations, buffered, ids, counts = [], [], set(), {}
    with Path(prediction).open("w") as handle:
        for i in range(len(data["frames"])):
            dets = detections[boundaries[i]:boundaries[i + 1]]
            start = time.perf_counter_ns()
            tracks = tracker.step(dets, data["T"][i], bool(data["blind"][i]))
            durations.append((time.perf_counter_ns() - start) / 1e6)
            for track in tracks:
                line = track.to_mot(img_w=width, img_h=height)
                if line is None:
                    continue
                ids.add(track.track_id)
                counts[track.frame] = counts.get(track.frame, 0) + 1
                if not cfg.realtime and (cfg.backfill or cfg.output_min_support_s):
                    buffered.append((track.frame, track.track_id, line))
                else:
                    handle.write(line + "\n")
            if cfg.realtime:
                handle.flush()
        if not cfg.realtime and (cfg.backfill or cfg.output_min_support_s):
            handle.writelines(line + "\n" for _, _, line in sorted(buffered))
    return {"video": Path(cache_path).stem, "frames": len(data["frames"]),
            "width": width, "height": height, "source_fps": float(data["fps"]),
            "predicted_ids": len(ids), "max_simultaneous_tracks": max(counts.values(), default=0),
            "reentries": tracker.reentries, "frames_with_output": len(counts),
            "tracker": latency(durations), "stabilizer": latency(data["stab_ms"])}, durations, data["stab_ms"].tolist()


def run(args):
    cfg = TrackerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    camera_correction = getattr(args, "camera_correction", "off") == "on"
    cache_dir, out = Path(args.cache_dir), Path(args.out)
    if args.no_gt:
        sequences = [(p.stem, p, None) for p in sorted(cache_dir.glob("*.npz"))]
    else:
        from primesol.evaluation import discover_videos
        sequences = [(name, cache_dir / f"{name}.npz", gt)
                     for name, _, gt in discover_videos(args.videos)]
        if any(gt is None for _, _, gt in sequences):
            raise ValueError("A sequence has no GT; use --no-gt for unlabelled caches")
    if not sequences:
        raise ValueError("No cache sequences found")
    for _, cache, _ in sequences:
        if not cache.is_file():
            raise ValueError(f"Missing cache: {cache.name}")
    out.mkdir(parents=True, exist_ok=True)
    rows, durations, stabilizer, accumulators, names = [], [], [], [], []
    for name, cache, gt in sequences:
        prediction = out / f"{name}.txt"
        row, elapsed, stab_ms = replay_cache(cache, prediction, cfg, camera_correction)
        rows.append(row)
        durations.extend(elapsed)
        stabilizer.extend(stab_ms)
        if gt is not None:
            from primesol.evaluation import mot_accumulator
            accumulators.append(mot_accumulator(gt, prediction))
            names.append(name)
    overall = {"video": "OVERALL", "frames": sum(r["frames"] for r in rows),
               "predicted_ids": sum(r["predicted_ids"] for r in rows),
               "max_simultaneous_tracks": max(r["max_simultaneous_tracks"] for r in rows),
               "reentries": sum(r["reentries"] for r in rows),
               "frames_with_output": sum(r["frames_with_output"] for r in rows),
               "tracker": latency(durations), "stabilizer": latency(stabilizer)}
    if args.no_gt:
        lines = ["| video | predicted IDs | max simultaneous | re-entries | frames with output |",
                 "|---|---:|---:|---:|---:|"]
        lines.extend(f'| {r["video"]} | {r["predicted_ids"]} | {r["max_simultaneous_tracks"]} | {r["reentries"]} | {r["frames_with_output"]} |'
                     for r in [*rows, overall])
        table = "\n".join(lines)
    else:
        from primesol.evaluation import markdown_table, score_sequences
        scores = score_sequences(accumulators, names)
        for row in [*rows, overall]:
            row["metrics"] = scores[row["video"]]
            row["ms_per_frame"] = row["tracker"]["mean_ms"]
            row["fps"] = 1000 / row["ms_per_frame"] if row["ms_per_frame"] else 0.0
        table = markdown_table([*rows, overall])
    timing_lines = []
    for row in [*rows, overall]:
        timing_lines.append(f'{row["video"]}: tracker ms/frame mean {row["tracker"]["mean_ms"]:.3f}, '
                            f'p95 {row["tracker"]["p95_ms"]:.3f}; '
                            f'cached stabilizer mean {row["stabilizer"]["mean_ms"]:.3f}, '
                            f'p95 {row["stabilizer"]["p95_ms"]:.3f}')
    hardware = f"{platform.system()} {platform.machine()} CPU"
    metadata = {"hardware": hardware, "config": asdict(cfg), "no_gt": args.no_gt,
                "camera_correction": "on" if camera_correction else "off",
                "timing": "All frames; tracker.step only, excludes cache I/O, detector, stabilization and MOT writing. FPS is tracker-only, not end-to-end. Stabilizer timings come from cache."}
    report = ("# ID layer cache replay\n\n" + hardware + f"; camera correction {metadata['camera_correction']}\n\n"
              + metadata["timing"]) + "\n\n" + table + "\n\n" + "\n".join(timing_lines) + "\n"
    (out / "results.md").write_text(report)
    (out / "results.json").write_text(json.dumps({"metadata": metadata, "videos": rows, "overall": overall}, indent=2, allow_nan=False) + "\n")
    print(report)
    return rows, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--videos", help="Practice root containing video/GT sequence folders")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", help="JSON file of TrackerConfig overrides")
    parser.add_argument("--no-gt", action="store_true", help="Replay all NPZ caches without videos or GT")
    parser.add_argument("--camera-correction", choices=("off", "on"), default="off",
                        help="off (default): identity transform; on: replay cached CameraMotion transforms")
    args = parser.parse_args()
    if not args.no_gt and not args.videos:
        parser.error("--videos is required unless --no-gt is set")
    try:
        run(args)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
