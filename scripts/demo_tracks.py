#!/usr/bin/env python3
"""Generate baseline (BoT-SORT) and PrimeSol (SkyTracker) tracks from cached detections.

Writes baseline.txt, ours.txt, ours_tracks.jsonl (shared per-frame track/event log
contract), and scores.json into --out-dir without modifying tracker behaviour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (_REPO_ROOT / "src", _SCRIPTS_DIR, _SCRIPTS_DIR / "case2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from case2_benchmark import replay_botsort
from diagnose_reentries import reuse_evidence
from eval_idlayer import IDENTITY, load_cache
from primesol.evaluation import load_mot, mot_accumulator, score_sequences
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.types import Track

DEFAULT_CACHE_DIR = Path("/Users/tahaanjum/projects/_reentry_out/cache_cal500")
DEFAULT_VIDEOS_DIR = Path("/Users/tahaanjum/projects/fara_test_sample/extracted/test_sample_clean")
DEFAULT_BOTSORT_CONFIG = _REPO_ROOT / "configs/botsort_drone.yaml"


def _clip_xywh(raw_xyxy: np.ndarray, width: int, height: int) -> list[float] | None:
    """Clip xyxy box to image bounds as Track.to_mot does and return [left, top, w, h]."""
    x1, y1, x2, y2 = (float(v) for v in raw_xyxy[:4])
    x1 = max(0.0, x1)
    y1 = max(0.0, y1)
    x2 = min(float(width), x2)
    y2 = min(float(height), y2)
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    return [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]


def _cue_breakdown(tracker: SkyTracker, lost: Any, candidate: Any, ctx: Any) -> dict[str, Any]:
    """Read-only breakdown of SkyTracker._reentry_cost cues and gap frames."""
    ev = dict(reuse_evidence(tracker, lost, candidate, ctx))
    last_seen_frame = int(round(lost.last_seen * tracker.fps))
    ev["gap_frames"] = max(1, int(ctx.frame - last_seen_frame))
    cfg = tracker.cfg
    gap = max(ctx.time_s - lost.last_seen, tracker._dt)
    scale = max(lost.size)
    variance = np.diag(lost.P)[:2] + np.diag(candidate.P)[:2] + (cfg.reentry_uncertainty_boxes * scale) ** 2
    pos_term = float(cfg.position_weight * np.sqrt(np.sum((candidate.x[:2] - lost.x[:2]) ** 2 / variance)))
    ratios = np.abs(np.log(candidate.size / lost.size))
    size_term = float(cfg.size_weight * ratios.sum())
    displacement = candidate.last_position - lost.last_position
    implied = displacement / gap
    old_vel = tracker._bounded_velocity(lost.last_velocity, lost.size)
    speed_fit = float(np.linalg.norm(implied - old_vel) / (cfg.max_speed_boxes_s * scale))
    old_speed, new_speed = float(np.linalg.norm(old_vel)), float(np.linalg.norm(candidate.x[2:]))
    direction = 0.0
    if old_speed > cfg.min_noise_px and new_speed > cfg.min_noise_px:
        direction = float(1.0 - np.clip(np.dot(old_vel, candidate.x[2:]) / (old_speed * new_speed), -1.0, 1.0))
    motion_term = float(cfg.motion_weight * (speed_fit + direction))
    ev["pos_cost"] = pos_term
    ev["size_cost"] = size_term
    ev["motion_cost"] = motion_term
    return ev


def _format_reentry_reason(win: dict[str, Any]) -> str:
    gap_f = int(win["gap_frames"])
    cost = win.get("cost")
    thresh = win.get("threshold")
    cues = ["motion", "size"] if win.get("motion_cost", 0.0) <= win.get("pos_cost", 0.0) + 1.0 else ["pos", "size"]
    cue_str = "+".join(cues)
    if cost is not None and thresh is not None:
        return f"re-entry: {cue_str} match, gap {gap_f} f (cost {cost:.2f}<{thresh:.2f})"
    return f"re-entry: {cue_str} match, gap {gap_f} f"


def _format_veto_reason(opt: dict[str, Any]) -> str:
    reason = opt["reason"]
    gap_f = int(opt["gap_frames"])
    if reason == "outside size ratio gate":
        return f"size ratio {opt['size_ratio']:.2f}>{opt['size_ratio_gate']:.1f} gate, gap {gap_f} f"
    if reason == "outside distance gate":
        return f"distance {opt['distance_px']:.0f}>{opt['gate_px']:.0f}px gate, gap {gap_f} f"
    if reason == "cost above reuse threshold":
        return f"cost {opt['cost']:.2f}>={opt['threshold']:.2f} thresh, gap {gap_f} f"
    if reason == "observed lifetimes overlap":
        return f"observed lifetimes overlap, gap {gap_f} f"
    return f"{reason}, gap {gap_f} f"


def _format_new_reason(candidate: Any, lost_options: list[dict[str, Any]]) -> str:
    hits = len(candidate.hits)
    if not lost_options:
        return f"new ID confirmed ({hits} hits, no lost tracks)"
    vetoed = [f"ID {o['id']}" for o in lost_options if o["reason"] != "eligible for joint assignment"]
    if vetoed:
        return f"new ID confirmed ({hits} hits; vetoed {', '.join(vetoed)})"
    return f"new ID confirmed ({hits} hits)"


class ObservedSkyTracker(SkyTracker):
    """Read-only observer subclass of SkyTracker capturing per-frame state and decisions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frame_observations: dict[int, tuple[Any, np.ndarray, float]] = {}
        self._frame_events: list[dict[str, Any]] = []
        self.last_frame_record: dict[str, Any] | None = None

    def _observe(
        self,
        track: Any,
        centre: np.ndarray,
        size: np.ndarray,
        box: np.ndarray,
        score: float,
        now: float,
        motion_reliable: bool = True,
    ) -> Track:
        observation = super()._observe(track, centre, size, box, score, now, motion_reliable=motion_reliable)
        self._frame_observations[id(track)] = (track, np.asarray(box, dtype=float).copy(), float(score))
        return observation

    def _confirm(self, candidates: list[Any], ctx: Any, allow_birth: bool = True) -> None:
        if not candidates:
            super()._confirm(candidates, ctx, allow_birth=allow_birth)
            return
        lost = [t for t in self.tracks if t.status == "lost"]
        lost_ids = {t.track_id for t in lost if t.track_id is not None}
        pre_options = [
            [_cue_breakdown(self, prev, candidate, ctx) for prev in lost]
            for candidate in candidates
        ]
        super()._confirm(candidates, ctx, allow_birth=allow_birth)
        for candidate, lost_options in zip(candidates, pre_options):
            if candidate.status != "active" or candidate.track_id is None:
                continue
            assigned_id = int(candidate.track_id)
            if assigned_id in lost_ids:
                win = next((o for o in lost_options if o["id"] == assigned_id), None)
                for opt in lost_options:
                    if opt["id"] == assigned_id or opt["reason"] == "eligible for joint assignment":
                        continue
                    if win is None or opt["distance_px"] < win["distance_px"] or opt["gap_frames"] < win["gap_frames"]:
                        self._frame_events.append({
                            "id": int(opt["id"]),
                            "kind": "veto",
                            "reason": _format_veto_reason(opt),
                        })
                self._frame_events.append({
                    "id": assigned_id,
                    "kind": "reentry",
                    "reason": _format_reentry_reason(win) if win is not None else "re-entry: joint assignment",
                })
            else:
                for opt in lost_options:
                    if opt["reason"] != "eligible for joint assignment":
                        self._frame_events.append({
                            "id": int(opt["id"]),
                            "kind": "veto",
                            "reason": _format_veto_reason(opt),
                        })
                self._frame_events.append({
                    "id": assigned_id,
                    "kind": "new",
                    "reason": _format_new_reason(candidate, lost_options),
                })

    def step(
        self,
        dets: np.ndarray,
        T_img2sky: np.ndarray,
        blind: bool = False,
        frame_bgr: np.ndarray | None = None,
    ) -> list[Track]:
        prev_track_ptrs = {id(t) for t in self.tracks}
        self._frame_observations = {}
        self._frame_events = []
        output = super().step(dets, T_img2sky, blind=blind, frame_bgr=frame_bgr)

        for track in self.tracks:
            if id(track) not in prev_track_ptrs and track.status == "tentative":
                self._frame_events.append({
                    "id": 0,
                    "kind": "held",
                    "reason": f"no ID yet: tentative hold ({len(track.hits)} hit, {self.cfg.confirm_s:.2f}s gate)",
                })

        frame_tracks: list[dict[str, Any]] = []
        for track in self.tracks:
            observed = id(track) in self._frame_observations
            last_seen_frame = int(round(track.last_seen * self.fps))
            frames_lost = 0 if observed else max(1, int(self.frame - last_seen_frame))
            box: list[float] | None = None
            if observed:
                raw_box = self._frame_observations[id(track)][1]
                box = _clip_xywh(raw_box, self.img_w, self.img_h)
            if track.status == "tentative" or track.track_id is None:
                state = "tentative"
                tid = 0
            elif track.status == "lost" or not observed or box is None:
                state = "lost"
                tid = int(track.track_id)
            else:
                state = "active"
                tid = int(track.track_id)
            sigma = float(np.sqrt(max(0.0, 0.5 * float(track.P[0, 0] + track.P[1, 1]))))
            frame_tracks.append({
                "id": tid,
                "box": box if state != "lost" else None,
                "sky": [round(float(track.cx), 2), round(float(track.cy), 2)],
                "state": state,
                "frames_lost": int(frames_lost),
                "sigma": sigma,
            })

        state_order = {"active": 0, "lost": 1, "tentative": 2}
        frame_tracks.sort(key=lambda t: (state_order.get(t["state"], 3), t["id"]))
        self.last_frame_record = {
            "frame": int(self.frame),
            "tracks": frame_tracks,
            "events": list(self._frame_events),
        }
        return output


def run_baseline_botsort(
    data: dict[str, Any],
    output_path: Path,
    *,
    video_path: Path | None = None,
    tracker_yaml: Path = DEFAULT_BOTSORT_CONFIG,
    max_frames: int = 0,
) -> dict[str, int]:
    """Replay Ultralytics BoT-SORT on cached detections and write 6-col MOT txt."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import IterableSimpleNamespace, YAML

    config = IterableSimpleNamespace(**YAML.load(tracker_yaml))
    if config.tracker_type != "botsort":
        raise ValueError(f"Expected tracker_type=botsort in {tracker_yaml}")

    n_total = int(len(data["frames"]))
    n_run = min(n_total, int(max_frames)) if max_frames > 0 else n_total
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if video_path is not None and video_path.is_file() and n_run == n_total:
        replay_botsort(video_path, data, config, output_path)
    else:
        tracker = BOTSORT(args=config, frame_rate=30)
        width, height = int(data["width"]), int(data["height"])
        order = np.argsort(data["frame_index"], kind="stable")
        rows = np.column_stack((
            data["boxes"][order],
            data["scores"][order],
            np.zeros(len(order)),
        )).astype(np.float32)
        boundaries = np.searchsorted(data["frame_index"][order], np.arange(1, n_total + 2))
        cap = cv2.VideoCapture(str(video_path)) if (video_path is not None and video_path.is_file()) else None
        try:
            with output_path.open("w", encoding="utf-8") as handle:
                for index in range(1, n_run + 1):
                    start, stop = boundaries[index - 1], boundaries[index]
                    image = None
                    if cap is not None:
                        ok, frame = cap.read()
                        if not ok or frame.shape[:2] != (height, width):
                            raise ValueError(f"Video frame {index} does not match cache: {video_path}")
                        image = frame
                    for row in tracker.update(Boxes(rows[start:stop], (height, width)), image):
                        x1, y1, x2, y2, identity, confidence, _, _ = row
                        track = Track(int(identity), index, np.array([x1, y1, x2, y2], dtype=float), float(confidence))
                        line = track.to_mot(img_w=width, img_h=height)
                        if line is not None:
                            handle.write(line + "\n")
        finally:
            if cap is not None:
                cap.release()

    pred_df = load_mot(output_path, missing_ok=True)
    return {
        "frames": n_run,
        "rows": int(len(pred_df)),
        "predicted_ids": int(pred_df.index.get_level_values("Id").nunique()) if not pred_df.empty else 0,
    }


def run_ours_skytracker(
    data: dict[str, Any],
    ours_mot_path: Path,
    ours_jsonl_path: Path,
    *,
    camera_correction: str = "off",
    max_frames: int = 0,
    cfg: TrackerConfig | None = None,
) -> dict[str, int]:
    """Replay deployed SkyTracker on cached detections; write 6-col MOT txt and JSONL track log."""
    if camera_correction not in ("off", "on"):
        raise ValueError("camera_correction must be 'off' or 'on'")
    use_camera = camera_correction == "on"
    width, height = int(data["width"]), int(data["height"])
    fps = float(data["fps"])
    cfg = cfg if cfg is not None else TrackerConfig()
    tracker = ObservedSkyTracker(fps, width, height, cfg)

    order = np.argsort(data["frame_index"], kind="stable")
    frame_indices = data["frame_index"][order]
    detections = np.column_stack((data["boxes"][order], data["scores"][order]))
    n_total = int(len(data["frames"]))
    n_run = min(n_total, int(max_frames)) if max_frames > 0 else n_total
    boundaries = np.searchsorted(frame_indices, np.arange(1, n_total + 2))

    ours_mot_path.parent.mkdir(parents=True, exist_ok=True)
    ours_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    rows = 0
    identities: set[int] = set()
    buffered: list[tuple[int, int, str]] = []

    with ours_mot_path.open("w", encoding="utf-8") as mot_handle, \
            ours_jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
        for i in range(n_run):
            dets = detections[boundaries[i]:boundaries[i + 1]]
            transform = data["T"][i] if use_camera else IDENTITY
            blind = bool(data["blind"][i]) if use_camera else False
            tracks = tracker.step(dets, transform, blind)
            for track in tracks:
                line = track.to_mot(img_w=width, img_h=height)
                if line is None:
                    continue
                rows += 1
                identities.add(track.track_id)
                if cfg.backfill:
                    buffered.append((track.frame, track.track_id, line))
                else:
                    mot_handle.write(line + "\n")
            if tracker.last_frame_record is not None:
                jsonl_handle.write(json.dumps(tracker.last_frame_record) + "\n")
        if cfg.backfill:
            mot_handle.writelines(line + "\n" for _, _, line in sorted(buffered))

    return {
        "frames": n_run,
        "rows": rows,
        "predicted_ids": len(identities),
        "reentries": int(tracker.reentries),
    }


def _score_against_gt(
    gt_path: Path,
    pred_path: Path,
    seq_name: str,
    iou: float = 0.5,
    max_frames: int = 0,
) -> dict[str, Any]:
    gt_df = load_mot(gt_path)
    pred_df = load_mot(pred_path, missing_ok=True)
    if max_frames > 0:
        if not gt_df.empty:
            gt_df = gt_df[gt_df.index.get_level_values("FrameId") <= max_frames]
        if not pred_df.empty:
            pred_df = pred_df[pred_df.index.get_level_values("FrameId") <= max_frames]
        import motmetrics as mm
        acc = mm.utils.compare_to_groundtruth(gt_df, pred_df, "iou", distth=1.0 - iou)
    else:
        acc = mot_accumulator(gt_path, pred_path, iou=iou)
    return score_sequences([acc], [seq_name])[seq_name]


def generate_demo_tracks(
    out_dir: Path,
    *,
    seq: str | None = None,
    cache_path: Path | None = None,
    video_path: Path | None = None,
    gt_path: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
    tracker_yaml: Path = DEFAULT_BOTSORT_CONFIG,
    camera_correction: str = "off",
    max_frames: int = 0,
    no_gt: bool = False,
) -> dict[str, Any]:
    """Produce baseline.txt, ours.txt, ours_tracks.jsonl and scores.json in out_dir."""
    if not seq and cache_path is None:
        raise ValueError("Provide --seq or --cache")
    seq_name = seq or Path(cache_path).stem
    resolved_cache = Path(cache_path) if cache_path is not None else Path(cache_dir) / f"{seq_name}.npz"
    if not resolved_cache.is_file():
        raise FileNotFoundError(f"Detection cache not found: {resolved_cache}")

    resolved_video = Path(video_path) if video_path is not None else None
    if resolved_video is None and seq:
        candidate_video = Path(videos_dir) / seq_name / "video.mp4"
        if candidate_video.is_file():
            resolved_video = candidate_video

    resolved_gt = Path(gt_path) if gt_path is not None else None
    if resolved_gt is None and not no_gt and seq:
        for candidate_gt in (
            Path(videos_dir) / seq_name / "gt/gt.txt",
            Path(videos_dir) / seq_name / "gt.txt",
        ):
            if candidate_gt.is_file():
                resolved_gt = candidate_gt
                break

    data = load_cache(resolved_cache)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_txt = out_dir / "baseline.txt"
    ours_txt = out_dir / "ours.txt"
    ours_jsonl = out_dir / "ours_tracks.jsonl"
    scores_json = out_dir / "scores.json"

    base_counts = run_baseline_botsort(
        data,
        baseline_txt,
        video_path=resolved_video,
        tracker_yaml=tracker_yaml,
        max_frames=max_frames,
    )
    ours_counts = run_ours_skytracker(
        data,
        ours_txt,
        ours_jsonl,
        camera_correction=camera_correction,
        max_frames=max_frames,
    )

    base_entry: dict[str, Any] = dict(base_counts)
    ours_entry: dict[str, Any] = dict(ours_counts)
    if resolved_gt is not None and not no_gt:
        if not resolved_gt.is_file():
            raise FileNotFoundError(f"GT file not found: {resolved_gt}")
        base_metrics = _score_against_gt(resolved_gt, baseline_txt, seq_name, max_frames=max_frames)
        ours_metrics = _score_against_gt(resolved_gt, ours_txt, seq_name, max_frames=max_frames)
        base_entry.update(base_metrics)
        base_entry["metrics"] = base_metrics
        ours_entry.update(ours_metrics)
        ours_entry["metrics"] = ours_metrics

    scores_payload = {
        "seq": seq_name,
        "frames": ours_counts["frames"],
        "cache": str(resolved_cache),
        "video": str(resolved_video) if resolved_video is not None else None,
        "gt": str(resolved_gt) if (resolved_gt is not None and not no_gt) else None,
        "camera_correction": camera_correction,
        "baseline": base_entry,
        "ours": ours_entry,
    }
    scores_json.write_text(json.dumps(scores_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return scores_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", help="Sequence folder/cache stem name")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for baseline.txt, ours.txt, ours_tracks.jsonl, scores.json")
    parser.add_argument("--cache", type=Path, help="Optional explicit detection cache NPZ path")
    parser.add_argument("--video", type=Path, help="Optional explicit video.mp4 path")
    parser.add_argument("--gt", type=Path, help="Optional explicit ground-truth MOT path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--tracker", type=Path, default=DEFAULT_BOTSORT_CONFIG)
    parser.add_argument("--camera-correction", choices=("off", "on"), default="off")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-gt", action="store_true")
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    try:
        result = generate_demo_tracks(
            args.out_dir,
            seq=args.seq,
            cache_path=args.cache,
            video_path=args.video,
            gt_path=args.gt,
            cache_dir=args.cache_dir,
            videos_dir=args.videos_dir,
            tracker_yaml=args.tracker,
            camera_correction=args.camera_correction,
            max_frames=args.max_frames,
            no_gt=args.no_gt,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
