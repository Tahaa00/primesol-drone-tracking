#!/usr/bin/env python3
"""Paired synthetic comparison with the frozen pre-motion tracker.

python scripts/bench_crossing_motion.py --out runs/crossing_motion.json
Use --seed-start 100 after freezing the implementation for fresh-seed evaluation.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bench_kalman_hungarian as audit
from primesol.skytrack import SkyTracker, TrackerConfig

BASELINE_REF = "de15ef79b0eced37426ab32e01b95948196f48b7"
BASELINE_SHA256 = "d92a87e8d1073a84ad4b14cf43a98e626e9227c0eabddfa539e78a33abfa88bc"
CONTROLS = ("right_angle_turn", "same_direction_overtake", "stop_restart", "crossing_turn")


class MotionHistoryTracker(SkyTracker):
    """Explicit experimental mode, independent of deployment defaults."""
    def __init__(self, fps, width, height, cfg=None):
        super().__init__(fps, width, height,
                         replace(cfg or TrackerConfig(), match_motion_weight=2.0))


def control_positions(scenario, t):
    if scenario == "right_angle_turn":
        return np.array([[500 + 80 * min(t, 3), 300 + 80 * max(0, t - 3)],
                         [1100 - 60 * t, 800.]])
    if scenario == "same_direction_overtake":
        return np.array([[550 + 80 * t, 534.], [650 + 40 * t, 546.]])
    if scenario == "stop_restart":
        return np.array([[500 + 80 * min(t, 2) + 80 * max(t - 4, 0), 300.],
                         [1100 - 40 * t, 700.]])
    if scenario == "crossing_turn":
        return np.array([[700 - abs(80 * (t - 3)), 534.],
                         [700 + abs(80 * (t - 3)), 546.]])
    return ORIGINAL_POSITIONS(scenario, t)


ORIGINAL_POSITIONS = audit.positions


def load_baseline(path=None, ref=BASELINE_REF):
    if path:
        source = Path(path).read_text()
    else:
        root = Path(__file__).resolve().parents[1]
        source = subprocess.run(
            ["git", "show", f"{ref}:src/primesol/skytrack.py"], cwd=root,
            capture_output=True, text=True, check=True).stdout
    digest = hashlib.sha256(source.encode()).hexdigest()
    if ref == BASELINE_REF and BASELINE_SHA256 and digest != BASELINE_SHA256:
        raise ValueError("Baseline source does not match the frozen audit implementation")
    name = "primesol._crossing_motion_baseline"
    module = types.ModuleType(name)
    module.__file__ = "<frozen skytrack baseline>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.SkyTracker, digest


def run_trial(tracker_class, scenario, fps, seed):
    instances = []
    class TimedTracker(tracker_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.durations = []
            instances.append(self)
        def step(self, *args, **kwargs):
            start = time.perf_counter()
            result = super().step(*args, **kwargs)
            self.durations.append(time.perf_counter() - start)
            return result
    previous_tracker, previous_positions = audit.SkyTracker, audit.positions
    try:
        audit.SkyTracker, audit.positions = TimedTracker, control_positions
        row = audit.sequence_trial(scenario, fps, seed)
    finally:
        audit.SkyTracker, audit.positions = previous_tracker, previous_positions
    durations = instances[0].durations[10:]
    row["tracker_ms_mean"] = float(np.mean(durations) * 1000)
    row["tracker_ms_p95"] = float(np.percentile(durations, 95) * 1000)
    return row


def summarize(pairs):
    summaries = []
    for scenario in dict.fromkeys(p["scenario"] for p in pairs):
        rows = [p for p in pairs if p["scenario"] == scenario]
        result = {"scenario": scenario, "runs": len(rows)}
        for variant in ("baseline", "motion"):
            values = [p[variant] for p in rows]
            result[variant] = {
                **{key + "_mean": float(np.mean([r[key] for r in values]))
                   for key in ("idf1", "mota", "initial_id_retention", "ids_created",
                               "tracker_ms_mean", "tracker_ms_p95")},
                "switches_total": sum(r["num_switches"] for r in values),
                "runs_with_switches": sum(r["num_switches"] > 0 for r in values),
                "idf1_worst": min(r["idf1"] for r in values)}
        result["idf1_improved_runs"] = sum(p["motion"]["idf1"] > p["baseline"]["idf1"] + 1e-12 for p in rows)
        result["idf1_worse_runs"] = sum(p["motion"]["idf1"] < p["baseline"]["idf1"] - 1e-12 for p in rows)
        summaries.append(result)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--baseline-ref", default=BASELINE_REF)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--fps", nargs="+", type=float, default=list(audit.FPS))
    parser.add_argument("--scenarios", nargs="+", choices=(*audit.SCENARIOS, *CONTROLS),
                        default=[*audit.SCENARIOS, *CONTROLS])
    args = parser.parse_args()
    if args.seeds <= 0 or any(not np.isfinite(fps) or fps <= 0 for fps in args.fps):
        parser.error("seeds and FPS must be positive")
    baseline, baseline_digest = load_baseline(args.baseline_source, args.baseline_ref)
    pairs = []
    keys = ("idf1", "mota", "num_switches", "ids_created", "initial_id_retention",
            "num_misses", "num_false_positives", "tracker_ms_mean", "tracker_ms_p95")
    for scenario in args.scenarios:
        for fps in args.fps:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                # Alternate run order to reduce systematic timing-order bias.
                order = (("baseline", baseline), ("motion", MotionHistoryTracker))
                if seed % 2:
                    order = order[::-1]
                row = {"scenario": scenario, "fps": fps, "seed": seed}
                for label, cls in order:
                    result = run_trial(cls, scenario, fps, seed)
                    row[label] = {k: result[k] for k in keys}
                    row["frames"] = result["frames"]
                pairs.append(row)
        print("Completed", scenario, flush=True)
    root = Path(__file__).resolve().parents[1]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": audit.hardware(), "baseline_ref": args.baseline_ref,
        "baseline_source_sha256": baseline_digest,
        "motion_source_sha256": hashlib.sha256((root / "src/primesol/skytrack.py").read_bytes()).hexdigest(),
        "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scenario_source_sha256": hashlib.sha256((root / "scripts/bench_kalman_hungarian.py").read_bytes()).hexdigest(),
        "protocol": {"fps": args.fps, "seed_start": args.seed_start, "seeds": args.seeds,
                     "motion_match_weight": 2.0,
                     "seconds": 6, "box_size_px": 20, "noise_px_per_axis": 3,
                     "dense_noise_px": 4, "dense_miss_rate": .15,
                     "transforms": "exact identity/pan, no camera estimator",
                     "scores": "0.9", "metrics": "MOT IoU>=0.5, equal-run means",
                     "timing": "tracker.step only; first 10 frames excluded; hosted CPU, not Pi or end-to-end",
                     "limits": "synthetic only; no real-video, detector, or Hailo validation"},
        "summary": summarize(pairs), "pairs": pairs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["summary"]:
        a, b = row["baseline"], row["motion"]
        print(f"{row['scenario']}: IDF1 {a['idf1_mean']:.3f}->{b['idf1_mean']:.3f}; "
              f"switches {a['switches_total']}->{b['switches_total']}; "
              f"better/worse {row['idf1_improved_runs']}/{row['idf1_worse_runs']}")


if __name__ == "__main__":
    main()
