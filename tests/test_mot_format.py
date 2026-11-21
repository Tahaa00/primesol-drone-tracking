"""Regression checks for Fara submission rows, legacy MOT boxes and ground truth."""
from io import StringIO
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
from primesol.result_format import open_result, result_path, write_result_frame


def track(box=(833, 0, 874, 22), track_id=1, frame=12):
    return Track(track_id=track_id, frame=frame, xyxy=np.array(box, dtype=float), conf=0.37)


def gt_line(t):
    """Fara gt.txt style: six columns plus literal 1,1,1 (as the provided gt files)."""
    return t.to_mot() + ",1,1,1"


def test_six_geometry_fields_without_confidence():
    line = track().to_mot()
    assert line == "12,1,833.00,0.00,41.00,22.00"
    columns = line.split(",")
    assert len(columns) == 6
    assert "0.37" not in line
    assert all(re.fullmatch(r"\d+\.\d{2}", value) for value in columns[2:6])


def test_fractional_coordinates():
    assert track((1.125, 2.375, 4.5, 8.5)).to_mot() == "12,1,1.12,2.38,3.38,6.12"


def test_clip_top_edge_without_changing_track():
    t = track((833, -8, 874, 22))
    assert t.to_mot(img_w=1024, img_h=576) == "12,1,833.00,0.00,41.00,22.00"
    np.testing.assert_array_equal(t.xyxy, [833, -8, 874, 22])


def test_clip_all_edges():
    assert track((-10, -8, 1200, 600)).to_mot(1024, 576) == "12,1,0.00,0.00,1024.00,576.00"


@pytest.mark.parametrize("bounds, expected", [
    ({}, "12,1,0.00,0.00,1200.00,600.00"),
    ({"img_w": 1024}, "12,1,0.00,0.00,1024.00,600.00"),
    ({"img_h": 576}, "12,1,0.00,0.00,1200.00,576.00"),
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
    lines = [gt_line(track(track_id=i, frame=1)) for i in range(1, 8)]
    path = tmp_path / "gt.txt"
    path.write_text("\n".join(lines) + "\n")
    loaded = mm.io.loadtxt(path, fmt="mot15-2D", min_confidence=-1)
    assert len(loaded) == 7
    assert list(loaded.index) == [(1, i) for i in range(1, 8)]
    assert loaded[["Confidence", "ClassId", "Visibility"]].eq(1).all().all()
    assert loaded[["Width", "Height"]].eq([41, 22]).all().all()


def test_demo_writes_multibox_and_empty_frames_beside_video(tmp_path, monkeypatch):
    frame = np.zeros((576, 1024, 3), dtype=np.uint8)
    frames = iter([(True, frame), (True, frame), (False, None)])
    fake_cv2 = ModuleType("cv2")
    fake_cv2.VideoCapture = lambda source: SimpleNamespace(read=lambda: next(frames),
                                                           isOpened=lambda: True, release=lambda: None)
    fake_track = ModuleType("primesol.track")
    seen_weights = []

    class FakeTracker:
        def __init__(self, weights, *args):
            seen_weights.append(weights)
            self.frame = 0

        def update(self, frame):
            self.frame += 1
            if self.frame == 2:
                return [track((1030, 10, 1040, 20), frame=2)]
            return [track((-1, -1, 1030, 580), track_id=i, frame=1) for i in range(1, 8)] + [
                track((1030, 10, 1040, 20), track_id=8, frame=1)
            ]

    fake_track.Tracker = FakeTracker
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "primesol.track", fake_track)
    output = tmp_path / "detection.txt"
    monkeypatch.setattr(sys, "argv", ["run_tracker.py", "--source", str(tmp_path / "video.mp4")])
    runpy.run_path(str(ROOT / "scripts/run_tracker.py"), run_name="__main__")
    assert seen_weights == ["yolov8s.pt"]
    rows = [line.split(",") for line in output.read_text().splitlines()]
    assert all(len(row) == 8 for row in rows)
    assert [",".join(row[:6]) for row in rows] == [
        f"1,{i},0.00,0.00,1024.00,576.00" for i in range(1, 8)
    ] + ["2,-1,0,0,0,0"]
    assert len({tuple(row[6:]) for row in rows[:7]}) == 1
    assert all(1_000_000_000 < float(row[6]) <= float(row[7]) for row in rows)


def test_organisers_example_and_empty_frame():
    output = StringIO()
    write_result_frame(output, 12, ["12,1,732.55,0.00,67.98,31.63"],
                       1763740800.412, 1763740800.447)
    write_result_frame(output, 13, [], 1763740800.448, 1763740800.481)
    assert output.getvalue().splitlines() == [
        "12,1,732.55,0.00,67.98,31.63,1763740800.412000,1763740800.447000",
        "13,-1,0,0,0,0,1763740800.448000,1763740800.481000",
    ]


def test_bad_timestamp_preserves_previous_file(tmp_path):
    path = result_path(tmp_path / "video.mp4")
    path.write_text("previous result\n")
    with pytest.raises(ValueError, match="timestamps"):
        with open_result(path) as stream:
            write_result_frame(stream, 1, [], 2.0, 1.0)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "previous result\n"


@pytest.mark.parametrize("size_args, expected", [([], (576, 1024)), (["--imgsz", "320,640"], (320, 640))])
def test_export_uses_static_opset_11_onnx(size_args, expected, monkeypatch):
    fake_ultralytics = ModuleType("ultralytics")
    exports = []
    fake_ultralytics.YOLO = lambda weights: SimpleNamespace(export=lambda **kwargs: exports.append(kwargs))
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr(sys, "argv", ["export.py", "--weights", "unused.pt", *size_args])
    runpy.run_path(str(ROOT / "scripts/export.py"), run_name="__main__")
    assert exports == [dict(format="onnx", imgsz=expected, opset=11, dynamic=False, half=False, simplify=False)]


@pytest.mark.parametrize("drone_count", [1, 3, 7])
def test_eval_scores_six_column_pred_against_nine_column_gt(tmp_path, monkeypatch, capsys, drone_count):
    tracks = [
        track((100 * i + frame, 10, 100 * i + frame + 41, 32), track_id=10 * i, frame=frame)
        for frame in range(1, 4) for i in range(1, drone_count + 1)
    ]
    gt, pred = tmp_path / "gt.txt", tmp_path / "pred.txt"
    gt.write_text("\n".join(gt_line(t) for t in tracks) + "\n")
    pred.write_text("\n".join(t.to_mot() for t in tracks) + "\n")
    monkeypatch.setattr(sys, "argv", ["eval_mot.py", "--gt", str(gt), "--pred", str(pred)])
    module = runpy.run_path(str(ROOT / "scripts/eval_mot.py"), run_name="__main__")
    assert "| IDF1 1.000 | MOTA 1.000 | IDsw 0 |" in capsys.readouterr().out
    loaded = module["load_mot"](pred)
    assert len(loaded) == len(tracks)
    assert loaded["Confidence"].eq(1).all()


def test_eval_loads_empty_file(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    module = runpy.run_path(str(ROOT / "scripts/eval_mot.py"))
    assert module["load_mot"](path).empty
