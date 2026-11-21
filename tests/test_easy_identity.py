"""Measured fast-flight evidence is opt-in and never licenses lost/blind reuse."""
from collections import deque
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'scripts')]
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState
from eval_idlayer import IDENTITY


def state(status='active', *, reliable=True, gap=False, reverse=False):
    points = [100., 120., 100. if reverse else 140.]
    times = [1/30, 2/30, 4/30 if gap else 3/30]
    return TrackState(x=np.array([140., 100., 900., 0.]), P=np.eye(4),
        size=np.array([20., 20.]), created=1/30, last_seen=times[-1],
        last_position=np.array([140., 100.]), last_velocity=np.array([900., 0.]),
        status=status, track_id=1, history=deque(dict(time_s=t,
            centre=np.array([x, 100.]), motion_reliable=reliable) for t,x in zip(times,points)))


def predict(track, enabled=True, blind=False):
    tracker = SkyTracker(30, 2000, 1000, TrackerConfig(active_velocity_evidence=enabled))
    tracker._predict(track, track.last_seen+1/30, blind)
    return track


def test_default_off_and_strict_bool():
    assert TrackerConfig().active_velocity_evidence is False
    for value in [1, 'on', None]:
        with pytest.raises(ValueError, match='active_velocity_evidence'):
            TrackerConfig(active_velocity_evidence=value)


def test_learned_fast_motion_is_preserved_without_changing_measurement():
    off, on = predict(state(), False), predict(state())
    assert off.x[2] == 240.
    assert on.x[2] == 900.
    np.testing.assert_array_equal(on.last_position, off.last_position)
    np.testing.assert_array_equal(on.size, off.size)


@pytest.mark.parametrize('kwargs', [dict(reliable=False), dict(gap=True), dict(reverse=True),
                                     dict(status='tentative'), dict(status='lost')])
def test_no_expansion_without_consecutive_unambiguous_active_motion(kwargs):
    a, b = predict(state(**kwargs)), predict(state(**kwargs), False)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.P, b.P)


def test_blind_keeps_prior_and_expansion_is_bounded():
    np.testing.assert_array_equal(predict(state(), blind=True).x,
                                  predict(state(), False, True).x)
    track = state()
    track.x[2] = 10000
    for i,h in enumerate(track.history):
        h['centre'][0] = i * 10000
    assert predict(track).x[2] == 4 * 240


def test_default_bytes_and_slow_motion_equal():
    default = SkyTracker(30, 2000, 1000)
    explicit = SkyTracker(30, 2000, 1000, TrackerConfig(active_velocity_evidence=False))
    enabled = SkyTracker(30, 2000, 1000, TrackerConfig(active_velocity_evidence=True))
    for f in range(60):
        det = np.array([[100+f, 200, 120+f, 220, .9]])
        original = det.copy()
        outputs = [[t.to_mot() for t in s.step(det, IDENTITY)] for s in (default,explicit,enabled)]
        assert outputs[0] == outputs[1] == outputs[2]
        np.testing.assert_array_equal(det, original)
