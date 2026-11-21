#!/usr/bin/env python3
"""Paired exact-cache replay and evidence for every MOT ID switch.

Camera correction, cloud, appearance and motion-history remain off. This measures
tracker-only CPU time, not live/Pi throughput. GT is used only after tracking.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, load_mot, mm, score_sequences
from primesol.skytrack import SkyTracker, TrackerConfig
from eval_idlayer import load_cache
from bench_kalman_hungarian import hardware

BOXES = ["X", "Y", "Width", "Height"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_truth(truth, data):
    if truth.empty or not truth.index.is_unique:
        raise ValueError("GT must be nonempty with unique frame/ID pairs")
    indices = truth.index.to_frame(index=False).to_numpy(dtype=float)
    boxes = truth[BOXES].to_numpy(dtype=float)
    if (not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all()
            or (indices < 1).any() or (indices[:, 0] > int(data["n_frames"])).any()
            or not np.isfinite(boxes).all() or (boxes[:, 2:] <= 0).any()):
        raise ValueError("GT frame/ID/boxes are invalid or outside cache frame range")


def grouped_detections(data):
    order = np.argsort(data["frame_index"], kind="stable")
    indices = data["frame_index"][order]
    dets = np.column_stack((data["boxes"][order], data["scores"][order]))
    edges = np.searchsorted(indices, np.arange(1, int(data["n_frames"]) + 2))
    return [dets[edges[i]:edges[i + 1]] for i in range(int(data["n_frames"]))]


class AssociationTrace(SkyTracker):
    """Read-only snapshots of exact costs, before observation updates; no extra solver."""
    def __init__(self, *args, trace_frames=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_frames, self.evidence = set(trace_frames), {}

    def step(self, *args, **kwargs):
        self._phase = 0
        return super().step(*args, **kwargs)

    def _match(self, tracks, indices, centres, sizes):
        phase = ("dedup_proposals", "high_score", "low_score")[self._phase]
        self._phase += 1
        if self.frame not in self.trace_frames:
            return super()._match(tracks, indices, centres, sizes)
        indices = np.asarray(indices, dtype=int)
        entry = {"phase": phase,
                 "tracks": [{"id": t.id, "status": t.status,
                     "created_frame": round(t.created * self.fps),
                     "last_seen_frame": round(t.last_seen * self.fps),
                     "predicted_state": t.x.tolist(), "position_variance": np.diag(t.P)[:2].tolist(),
                     "size": t.size.tolist()} for t in tracks],
                 "detections": [{"index": int(i), "centre": centres[i].tolist(),
                                  "size": sizes[i].tolist()} for i in indices]}
        if tracks and len(indices):
            costs, valid, unmatched = self._match_costs(tracks, indices, centres, sizes)
            entry.update(costs=costs.tolist(), valid=valid.tolist(), unmatched_costs=unmatched.tolist())
        result = super()._match(tracks, indices, centres, sizes)
        rows = {id(t): i for i, t in enumerate(tracks)}
        entry["chosen"] = [{"track_row": rows[id(t)], "detection_index": int(i)} for t, i in result[0]]
        self.evidence.setdefault(self.frame, []).append(entry)
        return result


def replay(data, cfg, trace_frames=None):
    cls = SkyTracker if trace_frames is None else AssociationTrace
    tracker = cls(float(data["fps"]), int(data["width"]), int(data["height"]), cfg,
                  **({"trace_frames": trace_frames} if trace_frames is not None else {}))
    lines, durations = [], []
    for dets in grouped_detections(data):
        start = time.perf_counter_ns()
        output = tracker.step(dets, np.eye(2, 3), False)
        durations.append((time.perf_counter_ns() - start) / 1e6)
        for track in output:
            line = track.to_mot(img_w=tracker.img_w, img_h=tracker.img_h)
            if line is not None:
                lines.append(line)
    content = (("\n".join(lines) + "\n") if lines else "").encode()
    return content, {"mean_ms": float(np.mean(durations)), "p95_ms": float(np.percentile(durations, 95)),
                     "frames": len(durations)}, getattr(tracker, "evidence", {})


def accumulator(truth, content):
    # Score the exact serialized output, including established MOT rounding and
    # the shared scorer's coordinate translation, without an intermediate file.
    import io
    import pandas as pd
    if content:
        pred = pd.read_csv(io.BytesIO(content), header=None,
                           names=["FrameId", "Id", *BOXES])
        pred[["X", "Y"]] -= 1
        pred = pred.set_index(["FrameId", "Id"])
    else:
        pred = pd.DataFrame(columns=["FrameId", "Id", *BOXES]).set_index(["FrameId", "Id"])
    return mm.utils.compare_to_groundtruth(truth, pred, "iou", distth=.5)


def switch_events(acc, truth, data):
    """Classify annotation continuity; never assume a GT gap proves an exit."""
    frames_by_id = {int(i): set(map(int, rows.index.get_level_values(0)))
                    for i, rows in truth.groupby(level=1)}
    dets_by_frame = grouped_detections(data)
    previous, result = {}, []
    for index, event in acc.events.iterrows():
        if event["Type"] not in {"MATCH", "SWITCH"}:
            continue
        frame, obj, hyp = int(index[0]), int(event["OId"]), int(event["HId"])
        if event["Type"] == "SWITCH" and obj in previous:
            last_frame, old_id = previous[obj]
            absent, unsupported, weak_only = [], [], []
            for f in range(last_frame + 1, frame + 1):
                if f not in frames_by_id[obj]:
                    absent.append(f)
                    continue
                gt_box = truth.loc[(f, obj), BOXES].to_numpy(dtype=float)[None]
                dets = dets_by_frame[f - 1]
                boxes = dets[:, :4].copy()
                boxes[:, :2] = np.maximum(0., boxes[:, :2])
                boxes[:, 2:] = np.minimum(boxes[:, 2:], [int(data["width"]), int(data["height"])])
                boxes[:, 2:] -= boxes[:, :2]
                # load_mot translates both GT and emitted MOT by (-1,-1).
                # Apply that same translation to cache boxes for support checks.
                boxes[:, :2] -= 1
                distances = mm.distances.iou_matrix(gt_box, boxes, max_iou=.5)
                supported = np.isfinite(distances[0]) & np.all(boxes[:, 2:] > 0, axis=1)
                if not np.any(supported & (dets[:, 4] >= TrackerConfig().lo)):
                    unsupported.append(f)
                elif not np.any(supported & (dets[:, 4] >= TrackerConfig().hi)):
                    weak_only.append(f)
            category = ("gt_gap" if absent else "continuous_gt_with_detection_gap" if unsupported
                        else "continuous_gt_with_detector_support")
            result.append({"frame": frame, "gt_id": obj, "previous_match_frame": last_frame,
                           "old_id": old_id, "new_id": hyp, "category": category,
                           "gt_absent_frames": absent, "no_eligible_iou_detection_frames": unsupported,
                           "low_score_only_frames": weak_only})
        previous[obj] = (frame, hyp)
    return result


def run(cache_dir, videos, out, reference_dir=None, edge_mode="current"):
    if edge_mode not in {"current", "off"}:
        raise ValueError("edge_mode must be current or off")
    base_cfg = TrackerConfig() if edge_mode == "current" else TrackerConfig(edge_margin_px=0.)
    out = Path(out)
    if out.exists():
        raise ValueError("Output directory already exists; choose a new comparison directory")
    sequences = discover_videos(videos)
    if not sequences:
        raise ValueError("No video/GT sequences found")
    inputs = []
    for name, video, gt in sequences:
        if gt is None:
            raise ValueError(f"{name}: missing ground truth")
        cache = Path(cache_dir) / f"{name}.npz"
        data = load_cache(cache)
        if int(data["n_frames"]) < 1:
            raise ValueError(f"{name}: empty cache")
        truth = load_mot(gt)
        validate_truth(truth, data)
        # Compare stream metadata and replayed boxes with the original Pi result.
        import cv2
        cap = cv2.VideoCapture(str(video))
        try:
            if (not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != int(data["width"])
                    or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != int(data["height"])
                    or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != int(data["n_frames"])
                    or abs(cap.get(cv2.CAP_PROP_FPS) - float(data["fps"])) > .01):
                raise ValueError(f"{name}: video/cache metadata differ")
        finally:
            cap.release()
        reference = prediction_path(reference_dir, name) if reference_dir else None
        if reference is not None and not reference.is_file():
            raise ValueError(f"{name}: missing reference predictions")
        inputs.append((name, cache, gt, data, truth, reference))
    records, predictions, accumulators = [], {}, {"off": [], "on": []}
    names = []
    for name, cache, gt, data, truth, reference in inputs:
        record = {"sequence": name, "cache_sha256": sha256(cache), "gt_sha256": sha256(gt),
                  "frames": int(data["n_frames"]), "fps": float(data["fps"]),
                  "width": int(data["width"]), "height": int(data["height"]),
                  "reference_sha256": sha256(reference) if reference else None}
        events = {}
        for mode in ("off", "on"):
            cfg = replace(base_cfg, match_uncertainty_penalty=mode == "on")
            content, timing, _ = replay(data, cfg)
            if mode == "off" and reference is not None and not replay_matches(reference, content):
                raise ValueError(f"{name}: baseline differs from reference; check source/cache/settings")
            acc = accumulator(truth, content)
            events[mode] = switch_events(acc, truth, data)
            metrics = score_sequences([acc], [name])[name]
            if len(events[mode]) != metrics["num_switches"]:
                raise AssertionError("Switch trace and official scorer disagree")
            accumulators[mode].append(acc)
            predictions[(name, mode)] = content
            record[mode] = {"metrics": metrics, "tracker_only": timing,
                            "mot_sha256": hashlib.sha256(content).hexdigest(), "switches": events[mode]}
        trace_frames = set()
        for event in [*events["off"], *events["on"]]:
            for anchor in (event["previous_match_frame"], event["frame"]):
                trace_frames.update(range(max(1, anchor - 2), min(int(data["n_frames"]), anchor + 2) + 1))
        for mode in ("off", "on"):
            cfg = replace(base_cfg, match_uncertainty_penalty=mode == "on")
            traced, _, evidence = replay(data, cfg, trace_frames)
            if traced != predictions[(name, mode)]:
                raise AssertionError("Instrumentation changed predictions")
            record[mode]["association_evidence"] = evidence
            record[mode]["instrumentation_byte_identical"] = True
            record[mode]["switch_categories"] = dict(Counter(e["category"] for e in events[mode]))
        record["baseline_reference_byte_identical"] = (
            predictions[(name, "off")] == reference.read_bytes() if reference is not None else None)
        record["baseline_reference_tracks_identical"] = True if reference is not None else None
        record["prediction_bytes_equal"] = predictions[(name, "off")] == predictions[(name, "on")]
        records.append(record)
        names.append(name)
    report = {"hardware": hardware(), "config_off": asdict(base_cfg),
              "config_on": asdict(replace(base_cfg, match_uncertainty_penalty=True)),
              "tracker_source_sha256": sha256(Path(__file__).resolve().parents[1] / "src/primesol/skytrack.py"),
              "diagnostic_source_sha256": sha256(__file__),
              "protocol": "Camera off; same ordered raw detections; official MOT scorer at IoU>=0.5; plain replay timing includes all frames and excludes I/O/inference. Trace replay checked separately.",
              "limits": "Continuous GT annotation is not proof of uninterrupted visibility; an annotation gap is not proof of exiting. Detector support uses IoU>=0.5 and lo=.05, not oracle associations. No reference supplied means baseline provenance is unverified. Host timing is not Pi end-to-end performance.",
              "sequences": records,
              "overall": {mode: score_sequences(accumulators[mode], names)["OVERALL"] for mode in ("off", "on")}}
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out.mkdir(parents=True)
    for (name, mode), content in predictions.items():
        folder = out / mode
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.txt").write_bytes(content)
    (out / "comparison.json").write_text(serialized)
    print(json.dumps(report["overall"], indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--videos", required=True, help="Practice root with video.mp4 and gt.txt/gt/gt.txt per sequence")
    parser.add_argument("--reference-dir", help="Original Pi baseline results; mismatched tracks abort")
    parser.add_argument("--edge-mode", choices=("current", "off"), default="current",
                        help="current: preserve main's edge defaults; off: reproduce pre-edge Pi references")
    parser.add_argument("--out", required=True, help="New directory; existing results are never overwritten")
    args = parser.parse_args()
    run(args.cache_dir, args.videos, args.out, args.reference_dir, args.edge_mode)


if __name__ == "__main__":
    main()
