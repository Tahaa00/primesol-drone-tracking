"""Stabilised sky-radar mini-map renderer for demo overlays."""
from __future__ import annotations

import colorsys
from collections import deque
from typing import Any, Iterable

import cv2
import numpy as np

_PANEL_BG = (24, 21, 18)
_GRID_COLOR = (38, 36, 34)
_RING_COLOR = (50, 47, 44)
_BORDER_COLOR = (95, 100, 110)
_TITLE_COLOR = (235, 235, 235)


def colour(identity: int) -> tuple[int, int, int]:
    """Return deterministic BGR colour matching render_cloud_demo.colour."""
    rgb = colorsys.hsv_to_rgb((int(identity) * 0.61803398875) % 1.0, 0.65, 1.0)
    return tuple(int(c * 255) for c in rgb[::-1])


def _blend_bg(color: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    a = float(np.clip(alpha, 0.0, 1.0))
    return tuple(int(round(_PANEL_BG[c] + a * (color[c] - _PANEL_BG[c]))) for c in range(3))


def _valid_xy(xy: Any) -> tuple[float, float] | None:
    if xy is None or len(xy) < 2:
        return None
    x, y = float(xy[0]), float(xy[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return (x, y)


class RadarHistory:
    """Maintains short per-track sky-coordinate trails across frames."""

    def __init__(self, max_len: int = 20) -> None:
        self.max_len = max(1, int(max_len))
        self.trails: dict[int, deque[tuple[float, float]]] = {}

    def update(self, frame_tracks: list[dict[str, Any]]) -> dict[int, list[tuple[float, float]]]:
        """Update trails from current frame tracks and prune dropped IDs."""
        present_ids: set[int] = set()
        for track in frame_tracks:
            tid = int(track["id"])
            present_ids.add(tid)
            if track.get("state") == "active":
                pt = _valid_xy(track.get("sky"))
                if pt is not None:
                    buf = self.trails.setdefault(tid, deque(maxlen=self.max_len))
                    buf.append(pt)
        for tid in list(self.trails):
            if tid not in present_ids:
                del self.trails[tid]
        return {tid: list(buf) for tid, buf in self.trails.items()}


def fit_world_bounds(
    jsonl_records: Iterable[dict[str, Any]],
    margin: float = 0.15,
    min_span: float = 100.0,
) -> tuple[float, float, float, float]:
    """Compute (xmin, ymin, xmax, ymax) enclosing all sky positions with margin."""
    xs: list[float] = []
    ys: list[float] = []
    for record in jsonl_records:
        for track in record.get("tracks", ()):
            pt = _valid_xy(track.get("sky"))
            if pt is not None:
                xs.append(pt[0])
                ys.append(pt[1])
    if not xs:
        span = max(1.0, float(min_span))
        return (0.0, 0.0, span, span)

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = max(xmax - xmin, float(min_span))
    dy = max(ymax - ymin, float(min_span))
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half_x = 0.5 * dx * (1.0 + 2.0 * max(0.0, float(margin)))
    half_y = 0.5 * dy * (1.0 + 2.0 * max(0.0, float(margin)))
    return (cx - half_x, cy - half_y, cx + half_x, cy + half_y)


def _draw_backdrop(panel: np.ndarray, width: int, height: int, top: int, pad: int) -> None:
    plot_w = max(1, width - 2 * pad)
    plot_h = max(1, height - top - pad)
    for frac in (0.25, 0.5, 0.75):
        gx = int(round(pad + frac * plot_w))
        gy = int(round(top + frac * plot_h))
        cv2.line(panel, (gx, top), (gx, height - pad), _GRID_COLOR, 1)
        cv2.line(panel, (pad, gy), (width - pad, gy), _GRID_COLOR, 1)
    cx = width // 2
    cy = top + plot_h // 2
    max_r = max(8, min(plot_w, plot_h) // 2)
    for frac in (0.33, 0.66, 1.0):
        cv2.circle(panel, (cx, cy), max(2, int(round(max_r * frac))), _RING_COLOR, 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        "SKY RADAR (stabilised)",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        _TITLE_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), _BORDER_COLOR, 1)


def _label_pos(px: int, py: int, text: str, width: int, height: int, top: int) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
    lx = int(np.clip(px + 6, 4, max(4, width - tw - 4)))
    ly = int(np.clip(py - 5, top + th + 2, max(top + th + 2, height - 6)))
    return (lx, ly)


def draw_radar(
    frame_tracks: list[dict[str, Any]],
    world_bounds: tuple[float, float, float, float],
    size: tuple[int, int] = (260, 260),
    history: dict[int, Any] | RadarHistory | None = None,
) -> np.ndarray:
    """Render a BGR radar mini-map panel for one frame's tracks."""
    width, height = max(64, int(size[0])), max(64, int(size[1]))
    panel = np.full((height, width, 3), _PANEL_BG, dtype=np.uint8)
    top, pad = 28, 12
    _draw_backdrop(panel, width, height, top, pad)

    xmin, ymin, xmax, ymax = (float(v) for v in world_bounds)
    span_x = max(1e-6, xmax - xmin)
    span_y = max(1e-6, ymax - ymin)
    plot_w = max(1, width - 2 * pad)
    plot_h = max(1, height - top - pad)
    scale = min(plot_w / span_x, plot_h / span_y)
    cx_world = 0.5 * (xmin + xmax)
    cy_world = 0.5 * (ymin + ymax)
    cx_panel = 0.5 * width
    cy_panel = top + 0.5 * plot_h

    def project(xy: tuple[float, float]) -> tuple[int, int]:
        px = int(round(cx_panel + (xy[0] - cx_world) * scale))
        py = int(round(cy_panel + (xy[1] - cy_world) * scale))
        return (px, py)

    trails: dict[int, Any] = {}
    if isinstance(history, RadarHistory):
        trails = history.trails
    elif isinstance(history, dict):
        trails = history

    for track in frame_tracks:
        state = track.get("state")
        if state not in ("active", "lost"):
            continue
        pt = _valid_xy(track.get("sky"))
        if pt is None:
            continue
        tid = int(track["id"])
        base_col = colour(tid)
        px, py = project(pt)

        if state == "active":
            pts = list(trails.get(tid, ()))
            if len(pts) >= 2:
                proj_pts = [project(p) for p in pts if _valid_xy(p) is not None]
                n_seg = len(proj_pts) - 1
                for i in range(n_seg):
                    frac = 0.2 + 0.7 * ((i + 1) / max(1, n_seg))
                    cv2.line(panel, proj_pts[i], proj_pts[i + 1], _blend_bg(base_col, frac), 1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 4, base_col, -1, cv2.LINE_AA)
            label = f"ID {tid}"
            cv2.putText(
                panel,
                label,
                _label_pos(px, py, label, width, height, top),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                base_col,
                1,
                cv2.LINE_AA,
            )
        else:
            frames_lost = max(0, int(track.get("frames_lost", 0)))
            alpha = max(0.1, 1.0 / (1.0 + 0.08 * frames_lost))
            faded_col = _blend_bg(base_col, alpha)
            sigma = float(track.get("sigma", 0.0))
            if np.isfinite(sigma) and sigma > 0.0:
                sigma_px = min(max(width, height) * 2, max(2, int(round(sigma * scale))))
                cv2.circle(panel, (px, py), sigma_px, faded_col, 1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 4, faded_col, 1, cv2.LINE_AA)
            label = f"ID {tid} ?"
            cv2.putText(
                panel,
                label,
                _label_pos(px, py, label, width, height, top),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                faded_col,
                1,
                cv2.LINE_AA,
            )

    return panel
