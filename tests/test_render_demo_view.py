"""Synthetic tests for scripts/render_demo_view.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import render_demo_view as rdv


def _make_synthetic_video(path: Path, n_frames: int = 10, width: int = 640, height: int = 480, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), 35, dtype=np.uint8)
            cx = 100 + i * 30
            cv2.circle(frame, (cx, 200), 14, (200, 210, 220), -1)
            writer.write(frame)
    finally:
        writer.release()


def _write_synthetic_inputs(tmp_path: Path, n_frames: int = 10) -> tuple[Path, Path, Path, Path, Path, Path]:
    video = tmp_path / "synth.mp4"
    _make_synthetic_video(video, n_frames=n_frames)

    gt_lines = []
    base_lines = []
    ours_lines = []
    jsonl_lines = []
    for f in range(1, n_frames + 1):
        x = 80.0 + (f - 1) * 30.0
        y = 180.0
        w, h = 40.0, 40.0
        gt_lines.append(f"{f},1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1")
        # Baseline drops on frames 4-5 and switches to ID 2 from frame 6
        if f <= 3:
            base_lines.append(f"{f},1,{x:.2f},{y:.2f},{w:.2f},{h:.2f}")
        elif f >= 6:
            base_lines.append(f"{f},2,{x:.2f},{y:.2f},{w:.2f},{h:.2f}")

        # Ours keeps ID 1; lost on frames 4-5 (frame 4 with predicted box, frame 5 out of sight)
        if f in (4, 5):
            tracks = [{
                "id": 1,
                "box": [x, y, w, h] if f == 4 else None,
                "sky": [x + w / 2, y + h / 2],
                "state": "lost",
                "frames_lost": f - 3,
                "sigma": 12.0 * (f - 3),
            }]
            events = []
        else:
            ours_lines.append(f"{f},1,{x:.2f},{y:.2f},{w:.2f},{h:.2f}")
            tracks = [{
                "id": 1,
                "box": [x, y, w, h],
                "sky": [x + w / 2, y + h / 2],
                "state": "active",
                "frames_lost": 0,
                "sigma": 4.0,
            }]
            events = []
            if f == 1:
                events.append({"id": 1, "kind": "new", "reason": "new track confirmed"})
            elif f == 6:
                events.append({"id": 1, "kind": "reentry", "reason": "re-entry: motion+size match, gap 2 f"})
        jsonl_lines.append(json.dumps({"frame": f, "tracks": tracks, "events": events}))

    gt = tmp_path / "gt.txt"
    baseline = tmp_path / "baseline.txt"
    ours = tmp_path / "ours.txt"
    ours_log = tmp_path / "ours_tracks.jsonl"
    scores = tmp_path / "scores.json"
    gt.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    baseline.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
    ours.write_text("\n".join(ours_lines) + "\n", encoding="utf-8")
    ours_log.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    scores.write_text(json.dumps({
        "baseline": {"idf1": 0.625, "num_switches": 1},
        "ours": {"idf1": 1.0, "num_switches": 0},
    }), encoding="utf-8")
    return video, baseline, ours, ours_log, gt, scores


def test_panel_downscales_to_1920_wide() -> None:
    side_w, side_h = rdv._compute_panel_size(1920, 1080, 720)
    assert side_w * 2 == 1920
    assert side_h == 540
    assert side_w % 2 == 0 and side_h % 2 == 0


def test_render_demo_view_synthetic(tmp_path: Path) -> None:
    video, baseline, ours, ours_log, gt, scores = _write_synthetic_inputs(tmp_path, n_frames=10)
    out_mp4 = tmp_path / "demo_view.mp4"

    stats = rdv.render_demo_view(
        video, baseline, ours, ours_log, out_mp4,
        gt_path=gt, scores_path=scores, height=360,
    )
    assert out_mp4.is_file()
    assert stats["frames"] == 10
    assert stats["width"] == 960  # 2 * (640 * 360 / 480) = 960
    assert stats["height"] == 360 + rdv._HEADER_H + rdv._FOOTER_H
    assert stats["left_ids_used"] == 2
    assert stats["right_ids_used"] == 1
    assert stats["left_switches"] == 1
    assert stats["right_switches"] == 0

    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    read_frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_frames.append(frame)
    finally:
        cap.release()

    assert len(read_frames) == 10
    assert read_frames[0].shape == (stats["height"], stats["width"], 3)
    # Left and right panels should differ (HUD, radar, lost ghost / reentry banner)
    mid = stats["width"] // 2
    left_crop = read_frames[5][rdv._HEADER_H:-rdv._FOOTER_H, :mid]
    right_crop = read_frames[5][rdv._HEADER_H:-rdv._FOOTER_H, mid:]
    assert not np.array_equal(left_crop, right_crop)


def test_render_demo_view_max_frames_and_no_gt(tmp_path: Path) -> None:
    video, baseline, ours, ours_log, _, _ = _write_synthetic_inputs(tmp_path, n_frames=10)
    out_mp4 = tmp_path / "demo_short.mp4"
    res = subprocess.run([
        sys.executable,
        str(ROOT / "scripts" / "render_demo_view.py"),
        "--video", str(video),
        "--baseline", str(baseline),
        "--ours", str(ours),
        "--ours-log", str(ours_log),
        "--out", str(out_mp4),
        "--max-frames", "5",
        "--height", "240",
    ], capture_output=True, text=True, check=True)
    stats = json.loads(res.stdout)
    assert stats["frames"] == 5
    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    count = 0
    try:
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    assert count == 5
