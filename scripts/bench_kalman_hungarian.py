#!/usr/bin/env python3
"""Fixed-seed synthetic audit, not detector, practice-video or Pi accuracy.

python scripts/bench_kalman_hungarian.py --out runs/kalman_hungarian.json
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState
from primesol.evaluation import mm

REFERENCE_COMMIT = "43568e7e047edcb52e09d9352b095bf2ba4d07a8"
FPS = (9.4, 18.25, 30.0)
IDENTITY = np.eye(3)[:2]
SCENARIOS = ("clean_linear", "noisy_linear", "crossing", "random_misses",
             "one_second_gap", "abrupt_turn", "exact_camera_pan", "clutter",
             "dense_crossing")


def rmse(errors):
    return float(np.sqrt(np.mean(errors)))


def kalman_trial(kind, fps, seed, process_noise_boxes_s=24.):
    """Oracle association isolates the filter from detection matching."""
    rng = np.random.default_rng(seed)
    tracker = SkyTracker(fps, 1920, 1080, TrackerConfig(process_noise_boxes_s=process_noise_boxes_s))
    def truth(t):
        if kind == "constant_velocity":
            return np.array([500 + 60 * t, 400 + 15 * t])
        if kind == "acceleration":
            return np.array([400 + 10 * t + 15 * t * t, 400.])
        if kind == "abrupt_turn":
            return np.array([500 + 80 * min(t, 3) - 80 * max(t - 3, 0), 400.])
        if kind == "weave":
            return np.array([500 + 50 * t, 400 + 50 * np.sin(2 * np.pi * t / 3)])
        raise ValueError(kind)
    centre = truth(0) + rng.normal(0, 3, 2)
    track = TrackState(
        x=np.r_[centre, 0., 0.], P=np.diag([9., 9., 25600., 25600.]),
        size=np.array([20., 20.]), created=0., last_seen=0.,
        last_position=centre.copy(), last_velocity=np.zeros(2),
        track_id=1, status="active")
    raw, predicted, filtered = [], [], []
    for frame in range(1, int(np.ceil(6 * fps))):
        t = frame / fps
        target = truth(t)
        observation = target + rng.normal(0, 3, 2)
        tracker._predict(track, t, False)
        prior = track.x[:2].copy()
        tracker._observe(track, observation, track.size.copy(),
                         np.r_[observation - 10, observation + 10], .9, t)
        if t >= 1:
            raw.append(np.sum((observation - target) ** 2))
            predicted.append(np.sum((prior - target) ** 2))
            filtered.append(np.sum((track.x[:2] - target) ** 2))
    return {"scenario": kind, "fps": fps, "seed": seed, "samples": len(raw),
            "raw_rmse_px": rmse(raw), "prediction_rmse_px": rmse(predicted),
            "filtered_rmse_px": rmse(filtered)}


def positions(scenario, t):
    if scenario == "dense_crossing":
        return np.array([[700 + direction * 75 * (t - 3 + phase), 520 + y]
                         for direction, phase, y in [(1, 0, 0), (-1, 0, 8),
                                                       (1, .25, 16), (-1, -.25, -8)]])
    if scenario == "crossing":
        return np.array([[700 + 80 * (t - 3), 534.], [700 - 80 * (t - 3), 546.]])
    if scenario == "abrupt_turn":
        return np.array([[500 + 100 * min(t, 3) - 100 * max(t - 3, 0), 300.],
                         [1100 - 60 * t, 700.]])
    return np.array([[300 + 70 * t, 300.], [1300 - 60 * t, 700.]])


def sequence_trial(scenario, fps, seed):
    rng = np.random.default_rng(seed)
    tracker = SkyTracker(fps, 1920, 1080, TrackerConfig())
    accumulator = mm.MOTAccumulator(auto_id=True)
    first_ids, retained, labelled = {}, 0, 0
    emitted, injected_misses, ambiguity = 0, 0, 0
    frame_count = int(np.ceil(6 * fps))
    for frame in range(frame_count):
        t = frame / fps
        centres = positions(scenario, t)
        offset = np.array([80 * np.sin(t), 30 * np.cos(1.3 * t)]) if scenario == "exact_camera_pan" else np.zeros(2)
        T = IDENTITY.copy()
        T[:, 2] = offset
        image_centres = centres - offset
        truth_boxes = np.column_stack((image_centres - 10, image_centres + 10))
        detections, labels = [], []
        for label, centre in enumerate(image_centres, start=1):
            miss = ((scenario in ("random_misses", "dense_crossing") and rng.random() < .15)
                    or (scenario == "one_second_gap" and label == 1 and 2 <= t < 3))
            if miss:
                injected_misses += 1
                continue
            sigma = 0 if scenario == "clean_linear" else (4 if scenario == "dense_crossing" else 3)
            z = centre + rng.normal(0, sigma, 2)
            detections.append([*(z - 10), *(z + 10), .9])
            labels.append(label)
        if scenario == "clutter":
            for _ in range(rng.poisson(.3)):
                z = rng.uniform([30, 30], [1890, 1050])
                detections.append([*(z - 10), *(z + 10), .9])
                labels.append(-1)
        dets = np.asarray(detections, dtype=float).reshape(-1, 5)
        labels = np.asarray(labels)
        order = rng.permutation(len(dets))
        dets, labels = dets[order], labels[order]
        output = tracker.step(dets, T, False)
        predicted = np.asarray([o.xyxy for o in output], dtype=float).reshape(-1, 4)
        truth_xywh, predicted_xywh = truth_boxes.copy(), predicted.copy()
        truth_xywh[:, 2:] -= truth_xywh[:, :2]
        predicted_xywh[:, 2:] -= predicted_xywh[:, :2]
        distances = mm.distances.iou_matrix(truth_xywh, predicted_xywh, max_iou=.5)
        accumulator.update(list(range(1, len(centres) + 1)),
                           [o.track_id for o in output], distances)
        emitted += len(output)
        for out in output:
            matches = np.flatnonzero(np.all(dets[:, :4] == out.xyxy, axis=1))
            if len(matches) != 1:
                ambiguity += 1
                continue
            label = int(labels[matches[0]])
            if label < 0:
                continue
            first_ids.setdefault(label, out.track_id)
            labelled += 1
            retained += out.track_id == first_ids[label]
    metrics = ["idf1", "mota", "num_switches", "num_misses", "num_false_positives"]
    row = mm.metrics.create().compute(accumulator, metrics=metrics, name="sequence").iloc[0]
    return {"scenario": scenario, "fps": fps, "seed": seed, "frames": frame_count,
            "drones": len(positions(scenario, 0)), "ids_created": tracker.ids_created,
            "reentries": tracker.reentries, "injected_missing_detections": injected_misses,
            "emitted_rows": emitted, "labelled_rows": labelled,
            "ambiguous_output_labels": ambiguity,
            "initial_id_retention": retained / labelled if labelled else 0.,
            **{k: float(row[k]) if k in ("idf1", "mota") else int(row[k]) for k in metrics}}


def aggregate(rows, fields):
    result = []
    for name in dict.fromkeys(r["scenario"] for r in rows):
        subset = [r for r in rows if r["scenario"] == name]
        result.append({"scenario": name, "runs": len(subset),
                       **{f + "_mean": float(np.mean([r[f] for r in subset])) for f in fields},
                       **({"idf1_worst": min(r["idf1"] for r in subset),
                           "switches_total": sum(r["num_switches"] for r in subset),
                           "runs_with_switches": sum(r["num_switches"] > 0 for r in subset)}
                          if "idf1" in fields else {})})
    return result


def hardware():
    cpu = platform.processor() or platform.machine()
    path = Path("/proc/cpuinfo")
    if path.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {"system": platform.system(), "machine": platform.machine(), "cpu": cpu,
            "python": platform.python_version(),
            "versions": {p: importlib.metadata.version(p) for p in
                         ("numpy", "scipy", "pandas", "motmetrics")}}


def source_provenance():
    root = Path(__file__).resolve().parents[1]
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=False)
        head = git.stdout.strip() if git.returncode == 0 else None
    except OSError:
        head = None
    paths = ("src/primesol/skytrack.py", "src/primesol/types.py",
             "src/primesol/evaluation.py", "scripts/bench_kalman_hungarian.py")
    return {"reference_commit": REFERENCE_COMMIT, "git_head": head,
            "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                              for p in paths}}


def noise_sensitivity(seeds=10):
    """Exploratory oracle-association sensitivity; does not tune defaults."""
    rows = []
    for noise in (6., 12., 24., 48.):
        for kind in ("constant_velocity", "acceleration", "abrupt_turn", "weave"):
            trials = [kalman_trial(kind, fps, seed, noise)
                      for fps in FPS for seed in range(seeds)]
            row = {"process_noise_boxes_s": noise, "scenario": kind, "runs": len(trials)}
            for field in ("raw_rmse_px", "prediction_rmse_px", "filtered_rmse_px"):
                row[field] = float(np.mean([r[field] for r in trials]))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--noise-sweep", action="store_true",
                        help="Also compare filter process noise with oracle associations")
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("seeds must be positive")
    start = time.perf_counter()
    kalman = [kalman_trial(kind, fps, seed)
              for kind in ("constant_velocity", "acceleration", "abrupt_turn", "weave")
              for fps in FPS for seed in range(args.seeds)]
    sequences = []
    for scenario in SCENARIOS:
        for fps in FPS:
            for seed in range(args.seeds):
                sequences.append(sequence_trial(scenario, fps, seed))
        print(f"Completed {scenario}", flush=True)
    result = {
        **source_provenance(), "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware(), "base_benchmark_elapsed_seconds": time.perf_counter() - start,
        "protocol": {"seeds": list(range(args.seeds)), "fps": list(FPS), "seconds": 6,
                     "box_size_px": 20, "measurement_noise_std_px_per_axis": 3,
                     "dense_crossing_noise_std": 4, "tracker": "default TrackerConfig",
                     "backfill": False, "cloud": False,
                     "camera_motion": "identity or exact supplied translation; no estimator",
                     "scoring": "motmetrics IoU>=0.5; equal-run means; GT includes missed detections",
                     "kalman": "known associations; first second excluded; Euclidean position RMSE",
                     "id_retention": "fraction of labelled emitted detections retaining first assigned ID; misses excluded",
                     "limits": "synthetic only; no detector, practice videos, Hailo or Pi validation"},
        "kalman_summary": aggregate(kalman, ("raw_rmse_px", "prediction_rmse_px", "filtered_rmse_px")),
        "tracking_summary": aggregate(sequences, ("idf1", "mota", "num_switches", "ids_created", "initial_id_retention")),
        "kalman_runs": kalman, "tracking_runs": sequences}
    if args.noise_sweep:
        result["process_noise_sensitivity"] = noise_sensitivity(args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("hardware", "base_benchmark_elapsed_seconds", "kalman_summary", "tracking_summary")}, indent=2))


if __name__ == "__main__":
    main()
