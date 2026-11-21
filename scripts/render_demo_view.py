#!/usr/bin/env python3
"""Offline split-screen demo renderer: Plain YOLO + BoT-SORT vs PrimeSol + ID-recovery."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import motmetrics as mm
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from primesol.demo_radar import RadarHistory, draw_radar, fit_world_bounds
from primesol.evaluation import load_mot
from render_cloud_demo import colour, text as draw_label

_BAR_BG = (22, 22, 26)
_DIVIDER_COLOR = (90, 95, 105)
_TEXT_LIGHT = (242, 242, 245)
_TEXT_MUTED = (190, 195, 205)
_HEADER_H = 44
_FOOTER_H = 40
_MAX_TOTAL_W = 1920


def load_mot_by_frame(path: Path, max_frames: int = 0) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    """Load a 6-column (or 9-column) MOT txt file grouped by 1-based frame index."""
    by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    if not path.is_file():
        raise FileNotFoundError(f"MOT file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            if max_frames > 0 and frame_id > max_frames:
                continue
            track_id = int(float(parts[1]))
            left, top, w, h = (float(parts[i]) for i in range(2, 6))
            by_frame[frame_id].append((track_id, (left, top, w, h)))
    return by_frame


def load_track_log(path: Path, max_frames: int = 0) -> dict[int, dict]:
    """Load shared-contract per-frame JSONL records keyed by 1-based frame index."""
    if not path.is_file():
        raise FileNotFoundError(f"Track log not found: {path}")
    records: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            frame_id = int(rec["frame"])
            if max_frames > 0 and frame_id > max_frames:
                continue
            records[frame_id] = rec
    return records


def compute_gt_switch_frames(gt_path: Path, pred_path: Path, iou: float = 0.5, max_frames: int = 0) -> list[int]:
    """Return sorted 1-based frame indices where motmetrics records an ID switch vs GT."""
    gt_df = load_mot(gt_path)
    pred_df = load_mot(pred_path, missing_ok=False)
    if max_frames > 0:
        if not gt_df.empty:
            gt_df = gt_df[gt_df.index.get_level_values("FrameId") <= max_frames]
        if not pred_df.empty:
            pred_df = pred_df[pred_df.index.get_level_values("FrameId") <= max_frames]
    if gt_df.empty or pred_df.empty:
        return []
    acc = mm.utils.compare_to_groundtruth(gt_df, pred_df, "iou", distth=1.0 - iou)
    events = acc.events
    if events.empty:
        return []
    switches = events[events["Type"] == "SWITCH"]
    return sorted(int(f) for f in switches.index.get_level_values("FrameId"))


def _compute_panel_size(src_w: int, src_h: int, target_height: int) -> tuple[int, int]:
    """Compute even (side_w, side_h) preserving aspect ratio with combined width <= 1920."""
    side_h = max(64, (int(target_height) // 2) * 2)
    side_w = max(64, int(round(src_w * side_h / src_h / 2.0)) * 2)
    if 2 * side_w > _MAX_TOTAL_W:
        side_w = _MAX_TOTAL_W // 2
        side_h = max(64, int(round(src_h * side_w / src_w / 2.0)) * 2)
    return side_w, side_h


def _draw_dashed_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
                      color: tuple[int, int, int], thickness: int = 2, dash: int = 8, gap: int = 6) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    step = dash + gap
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        sx, sy = int(round(x1 + dx * pos)), int(round(y1 + dy * pos))
        ex, ey = int(round(x1 + dx * end)), int(round(y1 + dy * end))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                      color: tuple[int, int, int], thickness: int = 2) -> None:
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness)


def _format_event_banner(event: dict) -> str:
    eid = int(event.get("id", -1))
    kind = str(event.get("kind", "event"))
    reason = str(event.get("reason", "")).strip()
    if kind == "reentry":
        for prefix in ("re-entry:", "reentry:", "re-acquired:", "reacquired:"):
            if reason.lower().startswith(prefix):
                reason = reason[len(prefix):].strip()
                break
        return f"ID {eid} re-acquired: {reason}" if reason else f"ID {eid} re-acquired"
    if eid > 0:
        return f"ID {eid} {kind}: {reason}" if reason else f"ID {eid} {kind}"
    return f"{kind}: {reason}" if reason else kind


def _draw_pill_banner(img: np.ndarray, msg: str, x: int, y: int, accent: tuple[int, int, int],
                      scale: float = 0.48) -> None:
    h, w = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad_x, pad_y = 6, 4
    bx = int(np.clip(x, 6, max(6, w - tw - 2 * pad_x - 6)))
    by = int(np.clip(y, th + pad_y + 4, max(th + pad_y + 4, h - baseline - pad_y - 6)))
    cv2.rectangle(img, (bx - pad_x, by - th - pad_y), (bx + tw + pad_x, by + baseline + pad_y), (18, 18, 22), -1)
    cv2.rectangle(img, (bx - pad_x, by - th - pad_y), (bx + tw + pad_x, by + baseline + pad_y), accent, 1)
    cv2.putText(img, msg, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, scale, _TEXT_LIGHT, 1, cv2.LINE_AA)


def _draw_top_hud(panel: np.ndarray, title: str, ids_used: int, id_switches: int, accent: tuple[int, int, int]) -> None:
    w = panel.shape[1]
    hud_h = 52
    roi = panel[0:hud_h, 0:w]
    overlay = np.full_like(roi, _BAR_BG)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, dst=roi)
    cv2.line(panel, (0, hud_h - 1), (w - 1, hud_h - 1), accent, 1)
    title_scale = 0.56 if w >= 560 else 0.44
    stat_scale = 0.46 if w >= 560 else 0.36
    cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, title_scale, _TEXT_LIGHT, 1, cv2.LINE_AA)
    stats = f"IDs used: {ids_used}  |  ID switches: {id_switches}"
    cv2.putText(panel, stats, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, stat_scale, accent, 1, cv2.LINE_AA)


def _draw_event_ticker(panel: np.ndarray, events: list[tuple[int, dict]], max_x: int) -> None:
    if not events or max_x < 140:
        return
    h = panel.shape[0]
    recent = events[-4:]
    line_h = 18
    box_h = 22 + len(recent) * line_h
    box_w = min(max_x - 16, 480)
    x0, y0 = 10, max(60, h - box_h - 10)
    roi = panel[y0:y0 + box_h, x0:x0 + box_w]
    if roi.size == 0:
        return
    overlay = np.full_like(roi, (18, 18, 22))
    cv2.addWeighted(overlay, 0.80, roi, 0.20, 0, dst=roi)
    cv2.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), (80, 85, 95), 1)
    cv2.putText(panel, "EVENTS (latest 4)", (x0 + 8, y0 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
    max_chars = max(18, (box_w - 16) // 7)
    for idx, (ev_frame, ev) in enumerate(recent):
        eid = int(ev.get("id", -1))
        kind = str(ev.get("kind", "event"))
        reason = str(ev.get("reason", "")).strip()
        prefix = f"f{ev_frame} ID {eid} [{kind}] " if eid > 0 else f"f{ev_frame} [{kind}] "
        line = prefix + reason
        if len(line) > max_chars:
            line = line[:max_chars - 3] + "..."
        col = colour(eid) if eid > 0 else _TEXT_LIGHT
        ly = y0 + 18 + (idx + 1) * line_h - 3
        cv2.putText(panel, line, (x0 + 8, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)


def _extract_side_metrics(blob: dict | None) -> tuple[float | None, int | None]:
    if not isinstance(blob, dict):
        return None, None
    inner = blob.get("metrics") if isinstance(blob.get("metrics"), dict) else blob
    idf1 = inner.get("idf1", inner.get("IDF1"))
    sw = inner.get("num_switches", inner.get("id_switches", inner.get("idsw", inner.get("IDSW"))))
    idf1_val = float(idf1) if idf1 is not None else None
    sw_val = int(sw) if sw is not None else None
    return idf1_val, sw_val


def _format_footer_text(scores_data: dict | None, left_ids: int, left_sw: int,
                        right_ids: int, right_sw: int) -> str:
    if isinstance(scores_data, dict):
        b_idf1, b_sw = _extract_side_metrics(scores_data.get("baseline"))
        o_idf1, o_sw = _extract_side_metrics(scores_data.get("ours"))
        if b_idf1 is not None or o_idf1 is not None:
            b_idf1_s = f"{b_idf1:.3f}" if b_idf1 is not None else "-"
            o_idf1_s = f"{o_idf1:.3f}" if o_idf1 is not None else "-"
            b_sw_s = str(b_sw) if b_sw is not None else str(left_sw)
            o_sw_s = str(o_sw) if o_sw is not None else str(right_sw)
            return (f"Final Score | Plain YOLO + BoT-SORT: IDF1 {b_idf1_s}, ID switches {b_sw_s}"
                    f"   ||   PrimeSol + ID-recovery: IDF1 {o_idf1_s}, ID switches {o_sw_s}")
    return (f"Summary | Plain YOLO + BoT-SORT: IDs {left_ids}, switches {left_sw}"
            f"   ||   PrimeSol + ID-recovery: IDs {right_ids}, switches {right_sw}")


def _reencode_h264(src_mp4: Path, dst_mp4: Path) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src_mp4),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0 and dst_mp4.is_file()


def render_demo_view(
    video_path: Path,
    baseline_path: Path,
    ours_path: Path,
    ours_log_path: Path,
    out_path: Path,
    *,
    gt_path: Path | None = None,
    scores_path: Path | None = None,
    max_frames: int = 0,
    height: int = 720,
) -> dict:
    """Render side-by-side comparison MP4 and return summary metadata."""
    if height < 64:
        raise ValueError("--height must be at least 64")
    if max_frames < 0:
        raise ValueError("--max-frames must be non-negative")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not np.isfinite(fps) or fps <= 0 or src_w <= 0 or src_h <= 0:
            raise ValueError("Source video has invalid FPS or dimensions")
        total_hint = min(raw_total, max_frames) if (raw_total > 0 and max_frames > 0) else (max_frames or raw_total)

        baseline_boxes = load_mot_by_frame(baseline_path, max_frames=max_frames)
        ours_boxes = load_mot_by_frame(ours_path, max_frames=max_frames)
        track_log = load_track_log(ours_log_path, max_frames=max_frames)

        left_switch_frames = compute_gt_switch_frames(gt_path, baseline_path, max_frames=max_frames) if gt_path else None
        right_switch_frames = compute_gt_switch_frames(gt_path, ours_path, max_frames=max_frames) if gt_path else None
        scores_data = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path else None

        side_w, side_h = _compute_panel_size(src_w, src_h, height)
        out_w = 2 * side_w
        out_h = _HEADER_H + side_h + _FOOTER_H
        sx, sy = side_w / src_w, side_h / src_h

        radar_w = min(260, max(120, side_w // 3))
        radar_h = min(220, max(110, side_h // 2 - 12))
        ordered_records = [track_log[k] for k in sorted(track_log)]
        world_bounds = fit_world_bounds(ordered_records)
        radar_history = RadarHistory()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="demo-view-") as scratch:
            raw_mp4 = Path(scratch) / "raw.mp4"
            h264_mp4 = Path(scratch) / "h264.mp4"
            writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
            if not writer.isOpened():
                raise ValueError("Cannot open output MP4 writer")

            left_seen: set[int] = set()
            right_seen: set[int] = set()
            active_banners: dict[int, tuple[int, str, tuple[int, int] | None]] = {}
            last_screen_anchor: dict[int, tuple[int, int]] = {}
            event_history: list[tuple[int, dict]] = []
            banner_duration_frames = max(1, int(round(1.5 * fps)))
            frame_num = 0
            left_sw = 0
            right_sw = 0

            try:
                while max_frames == 0 or frame_num < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_num += 1
                    base_img = cv2.resize(frame, (side_w, side_h), interpolation=cv2.INTER_AREA)
                    left_panel = base_img.copy()
                    right_panel = base_img.copy()

                    # LEFT side: Plain YOLO + BoT-SORT
                    l_items = baseline_boxes.get(frame_num, [])
                    for tid, (bx, by, bw, bh) in l_items:
                        left_seen.add(tid)
                        x1, y1 = int(round(bx * sx)), int(round(by * sy))
                        x2, y2 = int(round((bx + bw) * sx)), int(round((by + bh) * sy))
                        col = colour(tid)
                        cv2.rectangle(left_panel, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                        lx = int(np.clip(x1, 4, max(4, side_w - 80)))
                        draw_label(left_panel, f"ID {tid}", (lx, max(68, y1 - 6)), col, 0.5)
                    left_sw = (sum(1 for f in left_switch_frames if f <= frame_num)
                               if left_switch_frames is not None else len(left_seen))
                    _draw_top_hud(left_panel, "Plain YOLO + BoT-SORT", len(left_seen), left_sw, (110, 190, 255))

                    # RIGHT side: PrimeSol + ID-recovery layer
                    r_items = ours_boxes.get(frame_num, [])
                    current_anchors: dict[int, tuple[int, int]] = {}
                    for tid, (bx, by, bw, bh) in r_items:
                        right_seen.add(tid)
                        x1, y1 = int(round(bx * sx)), int(round(by * sy))
                        x2, y2 = int(round((bx + bw) * sx)), int(round((by + bh) * sy))
                        col = colour(tid)
                        cv2.rectangle(right_panel, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                        lx = int(np.clip(x1, 4, max(4, side_w - 80)))
                        draw_label(right_panel, f"ID {tid}", (lx, max(68, y1 - 6)), col, 0.5)
                        anchor = (x1, min(side_h - 24, y2 + 18))
                        current_anchors[tid] = anchor
                        last_screen_anchor[tid] = anchor

                    rec = track_log.get(frame_num, {})
                    frame_tracks = rec.get("tracks", [])
                    for tr in frame_tracks:
                        tid = int(tr["id"])
                        box = tr.get("box")
                        if box is not None and len(box) == 4 and np.isfinite(box).all():
                            bx, by, bw, bh = (float(v) for v in box)
                            x1 = int(np.clip(round(bx * sx), -64, side_w + 64))
                            y1 = int(np.clip(round(by * sy), -64, side_h + 64))
                            x2 = int(np.clip(round((bx + bw) * sx), -64, side_w + 64))
                            y2 = int(np.clip(round((by + bh) * sy), -64, side_h + 64))
                            anchor = (int(np.clip(x1, 8, side_w - 80)), min(side_h - 24, max(72, y2 + 18)))
                            current_anchors.setdefault(tid, anchor)
                            last_screen_anchor.setdefault(tid, anchor)
                            if tr.get("state") == "lost":
                                col = colour(tid)
                                faded = tuple(int(c * 0.75) for c in col)
                                _draw_dashed_rect(right_panel, x1, y1, x2, y2, faded, thickness=2)
                                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                                cv2.circle(right_panel, (cx, cy), 5, faded, 1, cv2.LINE_AA)
                                lost_f = int(tr.get("frames_lost", 0))
                                lx = int(np.clip(x1, 4, max(4, side_w - 110)))
                                draw_label(right_panel, f"ID {tid} ? ({lost_f}f)", (lx, max(68, y1 - 6)), faded, 0.44)

                    for ev in rec.get("events", []):
                        event_history.append((frame_num, ev))
                        eid = int(ev.get("id", -1))
                        banner_msg = _format_event_banner(ev)
                        anchor = current_anchors.get(eid) or last_screen_anchor.get(eid)
                        key = eid if eid > 0 else -(frame_num * 100 + len(active_banners))
                        active_banners[key] = (frame_num + banner_duration_frames, banner_msg, anchor)

                    fallback_idx = 0
                    for key in list(active_banners):
                        expiry, banner_msg, stored_anchor = active_banners[key]
                        if frame_num > expiry:
                            del active_banners[key]
                            continue
                        anchor = current_anchors.get(key) or stored_anchor
                        if anchor is None:
                            anchor = (12, 74 + fallback_idx * 26)
                            fallback_idx += 1
                        else:
                            active_banners[key] = (expiry, banner_msg, anchor)
                        col = colour(key) if key > 0 else (240, 200, 90)
                        _draw_pill_banner(right_panel, banner_msg, anchor[0], anchor[1], col)

                    right_sw = (sum(1 for f in right_switch_frames if f <= frame_num)
                                if right_switch_frames is not None else len(right_seen))
                    _draw_top_hud(right_panel, "PrimeSol: + ID-recovery layer", len(right_seen), right_sw, (110, 245, 160))

                    radar_history.update(frame_tracks)
                    radar_panel = draw_radar(frame_tracks, world_bounds, size=(radar_w, radar_h), history=radar_history)
                    rx0, ry0 = side_w - radar_w - 10, side_h - radar_h - 10
                    if rx0 >= 0 and ry0 >= 0:
                        roi = right_panel[ry0:ry0 + radar_h, rx0:rx0 + radar_w]
                        cv2.addWeighted(radar_panel, 0.88, roi, 0.12, 0, dst=roi)
                    _draw_event_ticker(right_panel, event_history, max_x=max(0, rx0 - 8))

                    canvas = np.full((out_h, out_w, 3), _BAR_BG, dtype=np.uint8)
                    canvas[_HEADER_H:_HEADER_H + side_h, 0:side_w] = left_panel
                    canvas[_HEADER_H:_HEADER_H + side_h, side_w:out_w] = right_panel
                    cv2.line(canvas, (side_w, _HEADER_H), (side_w, _HEADER_H + side_h - 1), _DIVIDER_COLOR, 2)

                    frame_lbl = (f"Frame {frame_num}/{total_hint}" if total_hint > 0 else f"Frame {frame_num}")
                    hdr_left = f"{frame_lbl}  |  {frame_num / fps:.2f}s"
                    hdr_right = "Same video, same detections"
                    cv2.putText(canvas, hdr_left, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, _TEXT_LIGHT, 1, cv2.LINE_AA)
                    (rw_txt, _), _ = cv2.getTextSize(hdr_right, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                    cv2.putText(canvas, hdr_right, (max(14, out_w - rw_txt - 14), 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, _TEXT_MUTED, 1, cv2.LINE_AA)
                    cv2.line(canvas, (0, _HEADER_H - 1), (out_w - 1, _HEADER_H - 1), _DIVIDER_COLOR, 1)

                    footer_txt = _format_footer_text(scores_data, len(left_seen), left_sw, len(right_seen), right_sw)
                    cv2.line(canvas, (0, _HEADER_H + side_h), (out_w - 1, _HEADER_H + side_h), _DIVIDER_COLOR, 1)
                    cv2.putText(canvas, footer_txt, (14, _HEADER_H + side_h + 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46 if out_w >= 1100 else 0.36, _TEXT_LIGHT, 1, cv2.LINE_AA)

                    writer.write(canvas)
            finally:
                writer.release()

            reencoded = _reencode_h264(raw_mp4, h264_mp4)
            shutil.copy2(h264_mp4 if reencoded else raw_mp4, out_path)
    finally:
        cap.release()

    return {
        "frames": frame_num,
        "width": out_w,
        "height": out_h,
        "fps": fps,
        "h264": reencoded,
        "left_ids_used": len(left_seen),
        "left_switches": left_sw,
        "right_ids_used": len(right_seen),
        "right_switches": right_sw,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline 6-col MOT txt")
    parser.add_argument("--ours", required=True, type=Path, help="Ours 6-col MOT txt")
    parser.add_argument("--ours-log", required=True, type=Path, help="Shared-contract per-frame JSONL")
    parser.add_argument("--out", required=True, type=Path, help="Output MP4 path")
    parser.add_argument("--gt", type=Path, default=None, help="Optional GT MOT txt for ID switch count")
    parser.add_argument("--scores", type=Path, default=None, help="Optional scores.json for footer summary")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)
    try:
        stats = render_demo_view(
            args.video, args.baseline, args.ours, args.ours_log, args.out,
            gt_path=args.gt, scores_path=args.scores,
            max_frames=args.max_frames, height=args.height,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
