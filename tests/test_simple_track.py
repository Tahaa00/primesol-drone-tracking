"""Synthetic identity checks requiring only pytest and NumPy."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.simple_track import SimpleTracker


def test_two_moving_boxes_keep_ids():
    tracker = SimpleTracker()
    for f in range(20):
        boxes = [[10 + f * 4, 20, 30 + f * 4, 40],
                 [210 - f * 4, 80, 230 - f * 4, 100]]
        # Detector order is not identity.
        order = [0, 1] if f % 2 == 0 else [1, 0]
        tracks = tracker.update(np.array(boxes)[order])
        assert [ident for ident, _ in tracks] == [j + 1 for j in order]


def test_reappears_after_30_missing_frames():
    tracker = SimpleTracker()
    for f in range(1, 6):
        tracks = tracker.update([[f * 3, 10, f * 3 + 20, 30]], frame=f)
    ident = tracks[0][0]
    for f in range(6, 36):
        assert tracker.update([], frame=f) == []
    assert tracker.update([[108, 10, 128, 30]], frame=36)[0][0] == ident


def test_expiration_and_frame_validation():
    tracker = SimpleTracker(max_lost=2)
    assert tracker.update([[0, 0, 10, 10]])[0][0] == 1
    for _ in range(3):
        tracker.update([])
    assert tracker.update([[0, 0, 10, 10]])[0][0] == 2
    with pytest.raises(ValueError, match="increase"):
        tracker.update([], frame=1)
