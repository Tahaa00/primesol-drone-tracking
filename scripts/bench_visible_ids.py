#!/usr/bin/env python3
"""Fixed paired synthetic visible-ID experiments; never detector or Pi accuracy."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.skytrack import SkyTracker, TrackerConfig
import bench_crossing_motion as crossing

BASELINE_REF = "1b6432f69054780c88fd2ed87c70e49e9c567392"
BASELINE_SHA256 = "04ccc03e9bc6356cea04a1b63b76af894fab91906051c717059f178905180674"
GAPS = ("gap_stationary", "gap_parallel", "gap_turn", "gap_return")
SCENARIOS = (*crossing.audit.SCENARIOS, *crossing.CONTROLS, *GAPS)


class UncertaintyTracker(SkyTracker):
    def __init__(self, fps, width, height, cfg=None):
        super().__init__(fps, width, height,
                         replace(cfg or TrackerConfig(), match_uncertainty_penalty=True))


def gap_frames(scenario, fps, seed, *, speed=None, scale=1.):
    """Designed short detector gaps with known identities; both GT objects stay in view.

    Jitter at the end of a gap probes uncertainty competition. gap_return instead
    observes only the previously missed object: recent tracks must not win by fiat.
    No score calibration is implied: all detections score 0.9.
    """
    rng = np.random.default_rng(seed)
    warmup, gap = int(np.ceil(fps)), max(1, int(np.floor(.2 * fps)))
    velocity = (60. if scenario in {"gap_parallel", "gap_turn"} else 0.) if speed is None else speed
    for frame in range(1, warmup + gap + int(np.ceil(fps)) + 1):
        t = (frame - 1) / fps
        centres = np.array([[300. + velocity * t, 200.],
                            [330. + velocity * t, 200.]])
        if scenario == "gap_return":
            centres[1, 0] = centres[0, 0] + 12.
        if scenario == "gap_turn":
            centres[0, 0] -= 2 * velocity * max(0., t - warmup / fps)
        truth = np.column_stack((centres - 10, centres + 10)) * scale
        detections, labels = [], []
        for i, centre in enumerate(centres):
            if i == 1 and warmup < frame <= warmup + gap:
                continue
            if scenario == "gap_return" and i == 0 and frame == warmup + gap + 1:
                continue
            # Keep the original stationary mechanism exact; seeded order tests
            # remove reliance on detection ordering. Other cases add small jitter.
            z = centre.copy()
            if scenario not in {"gap_stationary", "gap_return"}:
                z += rng.normal(0, .3, 2)
            if i == 0 and frame == warmup + gap and scenario != "gap_return":
                z[0] += 6.
            detections.append([*((z - 10) * scale), *((z + 10) * scale), .9])
            labels.append(i + 1)
        order = rng.permutation(len(detections))
        yield frame, truth, np.asarray(detections)[order], np.asarray(labels)[order]


def gap_trial(cls, scenario, fps, seed):
    tracker = cls(fps, 1920, 1080, TrackerConfig())
    acc = crossing.audit.mm.MOTAccumulator(auto_id=True)
    first, retained, labelled, durations = {}, 0, 0, []
    for frame, truth, dets, labels in gap_frames(scenario, fps, seed):
        start = time.perf_counter()
        output = tracker.step(dets, np.eye(2, 3))
        durations.append((time.perf_counter() - start) * 1000)
        pred = np.array([o.xyxy for o in output]).reshape(-1, 4)
        gt_xywh, pr_xywh = truth.copy(), pred.copy()
        gt_xywh[:, 2:] -= gt_xywh[:, :2]
        pr_xywh[:, 2:] -= pr_xywh[:, :2]
        distances = crossing.audit.mm.distances.iou_matrix(gt_xywh, pr_xywh, max_iou=.5)
        acc.update([1, 2], [o.track_id for o in output], distances)
        for out in output:
            index, = np.flatnonzero(np.all(dets[:, :4] == out.xyxy, axis=1))
            label = int(labels[index])
            first.setdefault(label, out.track_id)
            retained += out.track_id == first[label]
            labelled += 1
    keys = ["idf1", "mota", "num_switches", "num_misses", "num_false_positives"]
    metrics = crossing.audit.mm.metrics.create().compute(acc, metrics=keys, name="gap").iloc[0]
    return {"scenario": scenario, "fps": fps, "seed": seed, "frames": frame,
            "initial_id_retention": retained / labelled if labelled else 0.,
            "tracker_ms_mean": float(np.mean(durations[10:])),
            "tracker_ms_p95": float(np.percentile(durations[10:], 95)),
            **{k: float(metrics[k]) if k in {"idf1", "mota"} else int(metrics[k]) for k in keys}}


def trial(cls, scenario, fps, seed):
    digest = hashlib.sha256()
    class Recorded(cls):
        def step(self, *args, **kwargs):
            output = super().step(*args, **kwargs)
            for out in output:
                line = out.to_mot(img_w=self.img_w, img_h=self.img_h)
                if line is not None:
                    digest.update((line + "\n").encode())
            return output
    run = gap_trial if scenario in GAPS else crossing.run_trial
    result = run(Recorded, scenario, fps, seed)
    result["mot_sha256"] = digest.hexdigest()
    return result


def summarize(pairs):
    result = {"cases": len(pairs)}
    for variant in ("frozen", "off", "on"):
        rows = [p[variant] for p in pairs]
        result[variant] = {
            **{k + "_mean": float(np.mean([r[k] for r in rows])) for k in
               ("idf1", "mota", "initial_id_retention", "tracker_ms_mean", "tracker_ms_p95")},
            **{k: sum(r[k] for r in rows) for k in
               ("num_switches", "num_misses", "num_false_positives")}}
    changes = [p["on"]["idf1"] - p["off"]["idf1"] for p in pairs]
    result.update(idf1_improved=sum(d > 1e-12 for d in changes),
                  idf1_worse=sum(d < -1e-12 for d in changes),
                  idf1_worst_delta=min(changes),
                  default_byte_identical=all(p["frozen"]["mot_sha256"] == p["off"]["mot_sha256"] for p in pairs))
    return result


def run(out, baseline_source=None, seed_start=200, seeds=2, fps=(9.4, 18.25, 30.), scenarios=SCENARIOS):
    if seeds < 1 or not fps or any(not np.isfinite(f) or f < 5 for f in fps) or not scenarios:
        raise ValueError("Require positive seeds, FPS >= 5 and nonempty scenarios")
    baseline, digest = crossing.load_baseline(baseline_source, BASELINE_REF)
    if digest != BASELINE_SHA256:
        raise ValueError("Baseline source must match pinned main 1b6432f")
    pairs = []
    variants = [("frozen", baseline), ("off", SkyTracker), ("on", UncertaintyTracker)]
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        for rate in fps:
            for seed in range(seed_start, seed_start + seeds):
                row = {"scenario": scenario, "fps": rate, "seed": seed}
                order = variants[seed % 3:] + variants[:seed % 3]
                for label, cls in order:
                    row[label] = trial(cls, scenario, rate, seed)
                pairs.append(row)
        print("Completed", scenario, flush=True)
    root = Path(__file__).resolve().parents[1]
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "hardware": crossing.audit.hardware(), "baseline_ref": BASELINE_REF,
              "baseline_source_sha256": digest,
              "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in
                  ("src/primesol/skytrack.py", "src/primesol/types.py", "src/primesol/evaluation.py",
                   "scripts/bench_visible_ids.py", "scripts/bench_crossing_motion.py", "scripts/bench_kalman_hungarian.py")},
              "protocol": {"seed_start": seed_start, "seeds": seeds, "fps": list(fps),
                  "scenarios": list(scenarios), "config": "defaults; on changes match_uncertainty_penalty only",
                  "accuracy": "MOT IoU>=0.5; equal-run means, switches summed; no oracle inputs to tracker",
                  "timing": "host CPU step plus output hashing, excluding first 10 frames; no inference/decoding",
                  "limits": "Designed synthetic cases/new noise draws, not independent real footage; gap_stationary and gap_return seeds change order only; no confidence calibration"},
              "summary": summarize(pairs),
              "by_scenario": {s: summarize([p for p in pairs if p["scenario"] == s]) for s in scenarios},
              "pairs": pairs}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["summary"]["default_byte_identical"]:
        raise AssertionError("Disabled mode changed frozen baseline predictions")
    print(json.dumps(result["summary"], indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--seed-start", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--fps", nargs="+", type=float, default=[9.4, 18.25, 30.])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    args = parser.parse_args()
    run(args.out, args.baseline_source, args.seed_start, args.seeds, args.fps, args.scenarios)


if __name__ == "__main__":
    main()
