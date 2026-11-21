import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def test_preview_quit_preserves_last_complete_video_result(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    result = tmp_path / "detection.txt"
    result.write_text("last complete result\n")
    frame = np.zeros((16, 32, 3), dtype=np.uint8)
    capture = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, frame), release=lambda: None)
    cv2 = ModuleType("cv2")
    cv2.VideoCapture = lambda _: capture
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.putText = cv2.imshow = lambda *args: None
    cv2.waitKey = lambda _: ord("q")
    tracker = ModuleType("primesol.track")
    tracker.Tracker = lambda *args: SimpleNamespace(update=lambda image: [])
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "primesol.track", tracker)
    monkeypatch.setattr(sys, "argv", ["run_tracker.py", "--source", str(video), "--show"])
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_tracker.py"
    with pytest.raises(SystemExit, match="cancelled"):
        runpy.run_path(str(script), run_name="__main__")
    assert result.read_text() == "last complete result\n"
