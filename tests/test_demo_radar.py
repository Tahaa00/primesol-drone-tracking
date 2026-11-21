"""Tests for src/primesol/demo_radar.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.demo_radar import RadarHistory, colour, draw_radar, fit_world_bounds


def test_shape_and_dtype() -> None:
    panel = draw_radar([], (0.0, 0.0, 500.0, 500.0), size=(260, 260))
    assert panel.shape == (260, 260, 3)
    assert panel.dtype == np.uint8

    rect = draw_radar([], (0.0, 0.0, 500.0, 500.0), size=(320, 200))
    assert rect.shape == (200, 320, 3)
    assert rect.dtype == np.uint8


def test_empty_frame_no_crash_and_has_backdrop() -> None:
    panel = draw_radar([], (0.0, 0.0, 100.0, 100.0))
    assert panel.shape == (260, 260, 3)
    assert panel.std() > 0  # title, rings, grid, border drawn


def test_active_vs_lost_pixels_differ() -> None:
    bounds = (0.0, 0.0, 500.0, 500.0)
    active = [
        {"id": 1, "box": [240, 240, 20, 20], "sky": [250.0, 250.0], "state": "active", "frames_lost": 0, "sigma": 4.0}
    ]
    lost = [
        {"id": 1, "box": None, "sky": [250.0, 250.0], "state": "lost", "frames_lost": 2, "sigma": 28.0}
    ]
    img_active = draw_radar(active, bounds)
    img_lost = draw_radar(lost, bounds)
    assert not np.array_equal(img_active, img_lost)


def test_fade_monotone_with_frames_lost() -> None:
    bounds = (0.0, 0.0, 500.0, 500.0)
    empty = draw_radar([], bounds)

    def diff_energy(frames_lost: int) -> float:
        track = [
            {
                "id": 2,
                "box": None,
                "sky": [250.0, 250.0],
                "state": "lost",
                "frames_lost": frames_lost,
                "sigma": 20.0,
            }
        ]
        img = draw_radar(track, bounds)
        return float(np.abs(img.astype(np.float32) - empty.astype(np.float32)).sum())

    e1 = diff_energy(1)
    e10 = diff_energy(10)
    e30 = diff_energy(30)
    e80 = diff_energy(80)
    assert e1 > e10 > e30 > e80 > 0.0


def test_radar_history_and_dropped_track() -> None:
    bounds = (0.0, 0.0, 500.0, 500.0)
    hist = RadarHistory(max_len=3)
    for x in (100.0, 150.0, 200.0, 250.0):
        tracks = [
            {"id": 3, "box": [x, 200, 10, 10], "sky": [x, 200.0], "state": "active", "frames_lost": 0, "sigma": 3.0}
        ]
        trails = hist.update(tracks)
    assert len(trails[3]) == 3
    assert trails[3][0] == (150.0, 200.0)

    with_trail = draw_radar(tracks, bounds, history=hist)
    no_trail = draw_radar(tracks, bounds, history=None)
    assert not np.array_equal(with_trail, no_trail)

    # Dropped track disappears from history and from radar
    hist.update([])
    assert 3 not in hist.trails
    assert np.array_equal(draw_radar([], bounds, history=hist), draw_radar([], bounds))


def test_fit_world_bounds() -> None:
    assert fit_world_bounds([]) == (0.0, 0.0, 100.0, 100.0)

    single = [{"frame": 1, "tracks": [{"id": 1, "sky": [50.0, 60.0], "state": "active"}]}]
    xmin, ymin, xmax, ymax = fit_world_bounds(single, margin=0.1, min_span=100.0)
    assert xmin < 50.0 < xmax
    assert ymin < 60.0 < ymax
    assert np.isclose(xmax - xmin, 120.0)
    assert np.isclose(ymax - ymin, 120.0)

    records = [
        {"frame": 1, "tracks": [{"id": 1, "sky": [100.0, 200.0], "state": "active"}]},
        {"frame": 2, "tracks": [{"id": 1, "sky": [400.0, 500.0], "state": "lost"}]},
    ]
    b = fit_world_bounds(records, margin=0.2, min_span=50.0)
    assert np.allclose(b, (40.0, 140.0, 460.0, 560.0))


def test_tentative_and_nonfinite_ignored() -> None:
    bounds = (0.0, 0.0, 500.0, 500.0)
    empty = draw_radar([], bounds)
    weird = [
        {"id": 1, "box": None, "sky": [float("nan"), 100.0], "state": "active", "frames_lost": 0, "sigma": 5.0},
        {"id": 2, "box": [10, 10, 5, 5], "sky": [15.0, 15.0], "state": "tentative", "frames_lost": 0, "sigma": 5.0},
    ]
    assert np.array_equal(draw_radar(weird, bounds), empty)
    assert len(colour(1)) == 3
