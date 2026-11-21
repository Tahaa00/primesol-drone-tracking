"""Opt-in short-fragment recovery; no detector, training or practice GT."""
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'scripts')]
from primesol.skytrack import SkyTracker, TrackerConfig
from eval_idlayer import IDENTITY


def replay(enabled, *, gap=12, reverse=False, return_size=20, blind=False):
    tracker = SkyTracker(30, 2400, 1000, TrackerConfig(reentry_motion_bridge=enabled))
    first, returned = [], []
    def step(x=None, size=20):
        boxes = np.empty((0, 5)) if x is None else np.array([[x-size/2, 400-size/2, x+size/2, 400+size/2, .9]])
        return tracker.step(boxes, IDENTITY, blind=blind)
    for f in range(12):
        first.extend(step(100+20*f))
    for _ in range(gap):
        step()
    for f in range(12):
        x = 100+20*(12+gap+f) if not reverse else 100+20*(12+gap-f)
        returned.extend(step(x, return_size))
    return tracker, first, returned


def test_recovers_fast_short_fragment_without_changing_measurements():
    off, first_off, last_off = replay(False)
    on, first_on, last_on = replay(True)
    assert first_off[-1].track_id != last_off[-1].track_id
    assert first_on[-1].track_id == last_on[-1].track_id
    assert off.ids_created == 2 and on.ids_created == 1
    assert [(t.frame, t.xyxy.tolist()) for t in first_off+last_off] == [
        (t.frame, t.xyxy.tolist()) for t in first_on+last_on]


@pytest.mark.parametrize('kwargs', [dict(reverse=True), dict(return_size=100), dict(blind=True)])
def test_does_not_bridge_inconsistent_size_direction_or_blind(kwargs):
    _, first, last = replay(True, **kwargs)
    assert first and last
    assert first[-1].track_id != last[-1].track_id


def test_flag_is_boolean_and_default_off():
    assert TrackerConfig().reentry_motion_bridge is False
    for value in ('on', 1, None):
        with pytest.raises(ValueError, match='reentry_motion_bridge'):
            TrackerConfig(reentry_motion_bridge=value)


def test_slow_motion_and_inputs_unchanged():
    a = SkyTracker(30, 2000, 1000)
    b = SkyTracker(30, 2000, 1000, TrackerConfig(reentry_motion_bridge=True))
    for f in range(60):
        boxes = np.array([[100+f, 200, 120+f, 220, .9]])
        original = boxes.copy()
        ta, tb = a.step(boxes, IDENTITY), b.step(boxes, IDENTITY)
        assert [t.to_mot() for t in ta] == [t.to_mot() for t in tb]
        np.testing.assert_array_equal(boxes, original)


def test_noisy_history_does_not_license_fast_motion():
    tracker, _, _ = replay(True)
    track = tracker.tracks[0]
    for i, h in enumerate(track.history):
        h['centre'][1] += 200 * (-1)**i
    assert tracker._observed_velocity(track) is None


def test_long_gap_keeps_original_cost():
    tracker, _, _ = replay(True)
    lost = tracker.tracks[0]
    candidate = replace(lost, created=lost.last_seen+3, last_seen=lost.last_seen+3,
                        last_position=lost.last_position+np.array([1500, 0]))
    ctx = type('Context', (), {'time_s': candidate.last_seen})()
    assert not np.isfinite(tracker._reentry_cost(lost, candidate, ctx))
