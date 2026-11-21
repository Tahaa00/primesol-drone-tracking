"""Run only the practice-video result cell, with an in-memory camera and tracker."""
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


def test_colab_practice_video_writes_timed_results_and_confidence_copy(tmp_path, monkeypatch):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/train_yolo_colab_v4.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    source, = ("".join(c["source"]) for c in cells if "def video_in(folder):" in "".join(c["source"]))
    sequence = tmp_path / "practice" / "clip"
    (sequence / "gt").mkdir(parents=True)
    gt = sequence / "gt" / "gt.txt"
    gt.touch()
    video = sequence / "video.mp4"
    video.touch()
    run = tmp_path / "run"
    epoch = 1_700_000_000
    now = 0
    decoded = 0
    timestamps = []
    released = []

    def read():
        nonlocal decoded, now
        if decoded == 2:
            return False, None
        decoded += 1
        now = epoch + decoded
        return True, np.zeros((10, 20, 3), np.uint8)

    def wall_clock():
        timestamps.append(now)
        return now

    def track(image, **kwargs):
        nonlocal now
        assert kwargs["persist"] is True
        assert timestamps[-1] == epoch + decoded
        now += 0.125
        boxes = SimpleNamespace(xyxy=np.array([[-2, 1, 5, 4], [6, 6, 21, 15]]),
                                id=SimpleNamespace(int=lambda: np.array([7, 9])), conf=np.array([.72, .84]))
        return [SimpleNamespace(boxes=boxes if decoded == 1 else None)]

    cv2 = ModuleType("cv2")
    cv2.VideoCapture = lambda _: SimpleNamespace(read=read, isOpened=lambda: True, release=lambda: released.append(True))
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    env = dict(Path=Path, os=SimpleNamespace(path=SimpleNamespace(exists=lambda p: p == "/content/tests")),
               glob=SimpleNamespace(glob=lambda *args, **kwargs: [str(gt)]), RUN=run, CF=tmp_path,
               YOLO=lambda _: SimpleNamespace(track=track), BEST="unused.pt", IMGSZ=32,
               time=SimpleNamespace(time=wall_clock, perf_counter=lambda: 1.0), shutil=shutil)
    exec(compile(source, str(notebook), "exec"), env)
    result = sequence / "detection.txt"
    archive = run / "results" / sequence.name / "detection.txt"
    assert archive.read_bytes() == result.read_bytes()
    rows = [row.split(",") for row in result.read_text().splitlines()]
    assert [row[:6] for row in rows] == [
        ["1", "7", "0.00", "1.00", "5.00", "3.00"],
        ["1", "9", "6.00", "6.00", "14.00", "4.00"],
        ["2", "-1", "0", "0", "0", "0"],
    ]
    assert [list(map(float, row[6:])) for row in rows] == [
        [epoch + 1, epoch + 1.125], [epoch + 1, epoch + 1.125], [epoch + 2, epoch + 2.125]]
    conf_rows = (run / "results_with_conf" / "clip.txt").read_text().splitlines()
    assert conf_rows == [",".join(rows[0][:6] + ["0.720"]), ",".join(rows[1][:6] + ["0.840"])]
    assert released == [True]
