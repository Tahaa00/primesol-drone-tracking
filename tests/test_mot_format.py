"""Regression checks for Fara's gt.txt serialization and its script callers."""
import re
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import motmetrics as mm
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from primesol.types import Track


def track(box=(833, 0, 874, 22), track_id=1, frame=12):
    return Track(track_id=track_id, frame=frame, xyxy=np.array(box, dtype=float), conf=0.37)


def test_nine_column_contract():
    line = track().to_mot()
    assert line == "12,1,833.00,0.00,41.00,22.00,1,1,1"
    columns = line.split(",")
    assert len(columns) == 9
    assert columns[6:] == ["1", "1", "1"]
    assert all(re.fullmatch(r"\d+\.\d{2}", value) for value in columns[2:6])


def test_fractional_coordinates():
    assert track((1.125, 2.375, 4.5, 8.5)).to_mot() == "12,1,1.12,2.38,3.38,6.12,1,1,1"


def test_clip_top_edge_without_changing_track():
    t = track((833, -8, 874, 22))
    assert t.to_mot(img_w=1024, img_h=576) == "12,1,833.00,0.00,41.00,22.00,1,1,1"
    np.testing.assert_array_equal(t.xyxy, [833, -8, 874, 22])


def test_clip_all_edges():
    assert track((-10, -8, 1200, 600)).to_mot(1024, 576) == "12,1,0.00,0.00,1024.00,576.00,1,1,1"


@pytest.mark.parametrize("bounds, expected", [
    ({}, "12,1,0.00,0.00,1200.00,600.00,1,1,1"),
    ({"img_w": 1024}, "12,1,0.00,0.00,1024.00,600.00,1,1,1"),
    ({"img_h": 576}, "12,1,0.00,0.00,1200.00,576.00,1,1,1"),
])
def test_optional_image_bounds(bounds, expected):
    assert track((-10, -8, 1200, 600)).to_mot(**bounds) == expected


@pytest.mark.parametrize("box", [
    (-20, 10, -1, 20), (10, -20, 20, -1),
    (1030, 10, 1040, 20), (10, 580, 20, 600),
    (1024, 10, 1040, 20), (10, 576, 20, 600),
    (10, 10, 10, 20), (10, 10, 20, 10), (20, 10, 10, 20),
])
def test_empty_or_fully_outside_box_is_omitted(box):
    assert track(box).to_mot(1024, 576) is None


def test_seven_tracks_in_one_frame_load_as_nine_columns(tmp_path):
    lines = [track(track_id=i, frame=1).to_mot() for i in range(1, 8)]
    path = tmp_path / "gt.txt"
    path.write_text("\n".join(lines) + "\n")
    loaded = mm.io.loadtxt(path, fmt="mot15-2D", min_confidence=-1)
    assert len(loaded) == 7
    assert list(loaded.index) == [(1, i) for i in range(1, 8)]
    assert loaded[["Confidence", "ClassId", "Visibility"]].eq(1).all().all()
    assert loaded[["Width", "Height"]].eq([41, 22]).all().all()


def test_demo_passes_frame_dimensions_and_skips_empty_boxes(tmp_path, monkeypatch):
    frame = np.zeros((576, 1024, 3), dtype=np.uint8)
    frames = iter([(True, frame), (False, None)])
    fake_cv2 = ModuleType("cv2")
    fake_cv2.VideoCapture = lambda source: SimpleNamespace(read=lambda: next(frames))
    fake_track = ModuleType("primesol.track")
    seen_weights = []

    class FakeTracker:
        def __init__(self, weights, *args):
            seen_weights.append(weights)

        def update(self, frame):
            return [track((-1, -1, 1030, 580), track_id=i, frame=1) for i in range(1, 8)] + [
                track((1030, 10, 1040, 20), track_id=8, frame=1)
            ]

    fake_track.Tracker = FakeTracker
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "primesol.track", fake_track)
    output = tmp_path / "pred.txt"
    monkeypatch.setattr(sys, "argv", ["run_tracker.py", "--out", str(output)])
    runpy.run_path(str(ROOT / "scripts/run_tracker.py"), run_name="__main__")
    assert seen_weights == ["yolov8s.pt"]
    assert output.read_text().splitlines() == [
        f"1,{i},0.00,0.00,1024.00,576.00,1,1,1" for i in range(1, 8)
    ]


@pytest.mark.parametrize("size_args, expected", [([], (576, 1024)), (["--imgsz", "320,640"], (320, 640))])
def test_export_uses_static_opset_11_onnx(size_args, expected, monkeypatch):
    fake_ultralytics = ModuleType("ultralytics")
    exports = []
    fake_ultralytics.YOLO = lambda weights: SimpleNamespace(export=lambda **kwargs: exports.append(kwargs))
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr(sys, "argv", ["export.py", "--weights", "unused.pt", *size_args])
    runpy.run_path(str(ROOT / "scripts/export.py"), run_name="__main__")
    assert exports == [dict(format="onnx", imgsz=expected, opset=11, dynamic=False, half=False, simplify=False)]
