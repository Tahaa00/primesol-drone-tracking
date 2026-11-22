"""Parse 8-column Fara detection.txt files and compute projector summary stats."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


def parse_detection_file(path: Path) -> list[dict[str, Any]]:
    """Parse an 8-column Fara detection.txt file into row dicts.

    Format: frame,id,left,top,width,height,time_got_frame,time_answer
    Rows with id == -1 represent empty frames recorded for timing.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_num, raw_line in enumerate(stream, 1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",") if "," in line else line.split()
            if len(parts) != 8:
                raise ValueError(
                    f"Expected 8 columns on line {line_num}, got {len(parts)}"
                )
            values = [float(x) for x in parts]
            frame_f, identity_f = values[0], values[1]
            if not frame_f.is_integer() or frame_f < 1:
                raise ValueError(f"Invalid frame number on line {line_num}")
            if not identity_f.is_integer() or (identity_f != -1 and identity_f < 1):
                raise ValueError(f"Invalid track ID on line {line_num}")
            got, answer = values[6], values[7]
            if not math.isfinite(got) or not math.isfinite(answer) or answer < got:
                raise ValueError(f"Invalid timestamps on line {line_num}")

            rows.append(
                {
                    "frame": int(frame_f),
                    "id": int(identity_f),
                    "left": values[2],
                    "top": values[3],
                    "width": values[4],
                    "height": values[5],
                    "time_got_frame": got,
                    "time_answer": answer,
                    "latency_ms": (answer - got) * 1000.0,
                }
            )
    return rows


def compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-frame latency, throughput FPS, and ID counts."""
    if not rows:
        return {
            "frames": 0,
            "rows_with_drones": 0,
            "total_rows": 0,
            "unique_ids": [],
            "unique_id_count": 0,
            "fps": 0.0,
            "latency_ms": {
                "p50": 0.0,
                "p95": 0.0,
                "max": 0.0,
                "mean": 0.0,
            },
        }

    # Group timestamps per frame so multi-drone frames count once for latency.
    frame_bounds: dict[int, list[float]] = {}
    for row in rows:
        frame = row["frame"]
        got = row["time_got_frame"]
        answer = row["time_answer"]
        bounds = frame_bounds.get(frame)
        if bounds is None:
            frame_bounds[frame] = [got, answer]
        else:
            if got < bounds[0]:
                bounds[0] = got
            if answer > bounds[1]:
                bounds[1] = answer

    frame_latencies = np.array(
        [(ans - got) * 1000.0 for got, ans in frame_bounds.values()],
        dtype=float,
    )
    frames = len(frame_bounds)
    rows_with_drones = sum(1 for row in rows if row["id"] != -1)
    unique_ids = sorted({row["id"] for row in rows if row["id"] != -1})

    min_got = min(row["time_got_frame"] for row in rows)
    max_answer = max(row["time_answer"] for row in rows)
    elapsed = max_answer - min_got
    fps = (frames / elapsed) if elapsed > 0 else 0.0

    return {
        "frames": frames,
        "rows_with_drones": rows_with_drones,
        "total_rows": len(rows),
        "unique_ids": unique_ids,
        "unique_id_count": len(unique_ids),
        "fps": float(fps),
        "latency_ms": {
            "p50": float(np.percentile(frame_latencies, 50)),
            "p95": float(np.percentile(frame_latencies, 95)),
            "max": float(np.max(frame_latencies)),
            "mean": float(np.mean(frame_latencies)),
        },
    }


def load_results(path: Path, max_rows: int = 500) -> dict[str, Any]:
    """Parse detection.txt and return summary stats plus the first max_rows rows."""
    rows = parse_detection_file(path)
    return {
        "stats": compute_stats(rows),
        "rows": rows[:max_rows],
        "total_rows": len(rows),
    }
