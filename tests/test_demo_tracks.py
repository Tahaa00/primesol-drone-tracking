"""Synthetic unit and contract tests for scripts/demo_tracks.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/case2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import demo_tracks
from run_pipeline import run_pipeline
from primesol.mot_io import replay_matches


def _make_synthetic_dataset(tmp_path: Path, n_frames: int = 24) -> tuple[Path, Path, Path]:
    """Create a tiny synthetic video, detection cache NPZ, and GT MOT file.

    Timeline at 10 FPS (confirm_s=0.10s -> confirms on 2nd frame of consecutive hits):
    - Frames 1..6: Drone A visible near (100, 120), 24x24 -> held on frame 1, confirms ID 1 on frame 2.
    - Frames 7..14: Drone A absent (gap 8 frames = 0.8s > active_miss_s=0.2s -> becomes lost, sigma grows).
    - Frames 15..19: Drone A returns near (130, 120), 24x24 -> re-acquires ID 1 on frame 16 (reentry).
    - Frames 20..21: Drone A absent again.
    - Frames 22..24: Far large object at (520, 360), 120x120 -> vetoes ID 1 (distance/size gate) & births ID 2.
    """
    width, height, fps = 640, 480, 10.0
    video_path = tmp_path / "video.mp4"
    cache_path = tmp_path / "synth_seq.npz"
    gt_path = tmp_path / "gt.txt"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            img = np.full((height, width, 3), 28, dtype=np.uint8)
            cv2.circle(img, (80 + i * 10, 200), 10, (180, 190, 200), -1)
            writer.write(img)
    finally:
        writer.release()

    boxes_list: list[list[float]] = []
    scores_list: list[float] = []
    frame_idx_list: list[int] = []
    gt_lines: list[str] = []

    for f in range(1, n_frames + 1):
        if 1 <= f <= 6:
            x1, y1 = 100.0 + (f - 1) * 4.0, 120.0
            boxes_list.append([x1, y1, x1 + 24.0, y1 + 24.0])
            scores_list.append(0.92)
            frame_idx_list.append(f)
            gt_lines.append(f"{f},1,{x1:.2f},{y1:.2f},24.00,24.00,1,1,1")
        elif 15 <= f <= 19:
            x1, y1 = 128.0 + (f - 15) * 4.0, 122.0
            boxes_list.append([x1, y1, x1 + 24.0, y1 + 24.0])
            scores_list.append(0.91)
            frame_idx_list.append(f)
            gt_lines.append(f"{f},1,{x1:.2f},{y1:.2f},24.00,24.00,1,1,1")
        elif 22 <= f <= 24:
            x1, y1 = 480.0 + (f - 22) * 3.0, 320.0
            boxes_list.append([x1, y1, x1 + 120.0, y1 + 120.0])
            scores_list.append(0.95)
            frame_idx_list.append(f)
            gt_lines.append(f"{f},2,{x1:.2f},{y1:.2f},120.00,120.00,1,1,1")

    gt_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    T = np.broadcast_to(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), (n_frames, 2, 3)).copy()
    np.savez_compressed(
        cache_path,
        frames=np.arange(1, n_frames + 1, dtype=np.int64),
        boxes=np.asarray(boxes_list, dtype=np.float64).reshape(-1, 4),
        scores=np.asarray(scores_list, dtype=np.float64),
        frame_index=np.asarray(frame_idx_list, dtype=np.int64),
        T=T,
        blind=np.zeros(n_frames, dtype=bool),
        stab_ms=np.zeros(n_frames, dtype=np.float64),
        width=np.int64(width),
        height=np.int64(height),
        fps=np.float64(fps),
        n_frames=np.int64(n_frames),
    )
    return video_path, cache_path, gt_path


def _validate_jsonl_contract(jsonl_path: Path, expected_frames: int) -> list[dict]:
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == expected_frames
    records = [json.loads(ln) for ln in lines]

    valid_states = {"active", "lost", "tentative"}
    valid_event_kinds = {"reentry", "new", "held", "veto", "switch"}

    for idx, rec in enumerate(records, start=1):
        assert set(rec.keys()) == {"frame", "tracks", "events"}
        assert isinstance(rec["frame"], int) and rec["frame"] == idx
        assert isinstance(rec["tracks"], list)
        assert isinstance(rec["events"], list)

        for tr in rec["tracks"]:
            assert set(tr.keys()) == {"id", "box", "sky", "state", "frames_lost", "sigma"}
            assert isinstance(tr["id"], int)
            assert tr["state"] in valid_states
            assert isinstance(tr["frames_lost"], int) and tr["frames_lost"] >= 0
            assert isinstance(tr["sigma"], (int, float)) and np.isfinite(tr["sigma"]) and tr["sigma"] > 0.0
            assert isinstance(tr["sky"], list) and len(tr["sky"]) == 2
            assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in tr["sky"])

            box = tr["box"]
            if tr["state"] == "lost":
                assert box is None
                assert tr["frames_lost"] >= 1
            elif tr["state"] == "active":
                assert tr["frames_lost"] == 0
                assert isinstance(box, list) and len(box) == 4
                assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in box)
                assert box[2] > 0 and box[3] > 0

        for ev in rec["events"]:
            assert set(ev.keys()) == {"id", "kind", "reason"}
            assert isinstance(ev["id"], int)
            assert ev["kind"] in valid_event_kinds
            assert isinstance(ev["reason"], str) and len(ev["reason"].strip()) > 0

    return records


def test_demo_tracks_matches_run_pipeline_and_validates_contract(tmp_path: Path) -> None:
    n_frames = 24
    video_path, cache_path, gt_path = _make_synthetic_dataset(tmp_path, n_frames=n_frames)
    out_dir = tmp_path / "out"

    scores = demo_tracks.generate_demo_tracks(
        out_dir,
        seq="synth_seq",
        cache_path=cache_path,
        video_path=video_path,
        gt_path=gt_path,
    )

    baseline_txt = out_dir / "baseline.txt"
    ours_txt = out_dir / "ours.txt"
    ours_jsonl = out_dir / "ours_tracks.jsonl"
    scores_json = out_dir / "scores.json"

    assert baseline_txt.is_file()
    assert ours_txt.is_file()
    assert ours_jsonl.is_file()
    assert scores_json.is_file()

    # Cached replay and timed pipeline output describe the same tracks.
    pipeline_out = tmp_path / "pipeline_ours.txt"
    run_pipeline(video_path, pipeline_out, cache=cache_path)
    assert replay_matches(pipeline_out, ours_txt.read_bytes())

    # Validate JSONL contract and lifecycle semantics.
    records = _validate_jsonl_contract(ours_jsonl, expected_frames=n_frames)

    # Check sigma growth across lost frames 7..14 for ID 1.
    lost_sigmas = [
        tr["sigma"]
        for rec in records[6:14]
        for tr in rec["tracks"]
        if tr["id"] == 1 and tr["state"] == "lost"
    ]
    assert len(lost_sigmas) == 8
    assert all(b > a for a, b in zip(lost_sigmas, lost_sigmas[1:]))

    # Check that key decision kinds ('held', 'new', 'reentry', 'veto') were observed.
    all_kinds = {ev["kind"] for rec in records for ev in rec["events"]}
    assert {"held", "new", "reentry", "veto"}.issubset(all_kinds)

    # Verify scores.json content.
    loaded_scores = json.loads(scores_json.read_text(encoding="utf-8"))
    assert loaded_scores["frames"] == n_frames
    assert loaded_scores["ours"]["idf1"] == scores["ours"]["idf1"]
    assert "num_switches" in loaded_scores["ours"]
    assert "idf1" in loaded_scores["baseline"]


def test_demo_tracks_cli_max_frames(tmp_path: Path) -> None:
    video_path, cache_path, gt_path = _make_synthetic_dataset(tmp_path, n_frames=12)
    out_dir = tmp_path / "cli_out"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/demo_tracks.py"),
            "--seq", "synth_seq",
            "--cache", str(cache_path),
            "--video", str(video_path),
            "--gt", str(gt_path),
            "--out-dir", str(out_dir),
            "--max-frames", "6",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["frames"] == 6
    _validate_jsonl_contract(out_dir / "ours_tracks.jsonl", expected_frames=6)
