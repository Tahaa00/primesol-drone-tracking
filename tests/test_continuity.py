"""Opt-in continuity gates, priority, stale reuse and frozen six-column output."""
from collections import deque
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from primesol.skytrack import ReentryContext, SkyTracker, TrackerConfig, TrackState

IDENTITY = np.eye(3)[:2]


def state(x=0., status='active', last_seen=6 / 30, identity=1):
    return TrackState(x=np.array([x, 100., 0., 0.]), P=np.eye(4),
                      size=np.array([20., 20.]), created=1 / 30, last_seen=last_seen,
                      last_position=np.array([x, 100.]), last_velocity=np.zeros(2),
                      track_id=identity, status=status, history=deque())


@pytest.mark.parametrize('kwargs', [dict(continuity='yes'), dict(continuity_reuse_frames=-1),
    dict(continuity_reuse_frames=1.5), dict(continuity_reuse_frames=True),
    dict(continuity_gate_growth=-1), dict(continuity_gate_growth=float('nan'))])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)


@pytest.mark.parametrize('mode, expected', [('off', None), ('on', 1)])
def test_missed_active_has_priority_over_tentative(mode, expected):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity=mode))
    tracker.frame = 10
    active, tentative = state(0), state(8., 'tentative', identity=None)
    pairs, _, _ = tracker._match([active, tentative], [0], np.array([[8., 100.]]), np.array([[20., 20.]]))
    assert pairs[0][0].id == expected


@pytest.mark.parametrize('mode, matched', [('off', False), ('on', True)])
def test_gap_widens_mahalanobis_gate(mode, matched):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity=mode))
    tracker.frame = 10
    pairs, _, _ = tracker._match([state()], [0], np.array([[12., 100.]]), np.array([[20., 20.]]))
    assert bool(pairs) == matched


def test_widening_is_bounded_and_size_gate_remains():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity='on'))
    tracker.frame = 100
    for centre, size in [([100., 100.], [20., 20.]), ([0., 100.], [80., 80.])]:
        pairs, _, _ = tracker._match([state()], [0], np.array([centre]), np.array([size]))
        assert not pairs


@pytest.mark.parametrize('mode, gap, expected', [('off', 4, 2), ('on', 4, 1), ('on', 3, 2)])
def test_stale_active_reuse_strict_frame_threshold(mode, gap, expected):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity=mode))
    tracker.frame = 10
    old = state(last_seen=(10 - gap) / 30)
    candidate = state(status='tentative', last_seen=10 / 30, identity=None)
    candidate.created = (11 - gap) / 30
    tracker.tracks = [old, candidate]
    tracker.ids_created = tracker.max_simultaneous = 1
    ctx = ReentryContext(10, 10 / 30, 30, 1000, 600, IDENTITY, False, frozenset({1}))
    tracker._confirm([candidate], ctx)
    assert candidate.id == expected
    assert len({t.id for t in tracker.tracks}) == len(tracker.tracks)
    assert (all(t is not old for t in tracker.tracks)) if expected == 1 else (tracker.tracks[0] is old)


def frozen_stream(tracker):
    rng = np.random.default_rng(491)
    lines = []
    for frame in range(180):
        boxes = []
        if frame < 60 or frame >= 105:
            x = 100 + 3 * frame + rng.normal(0, .5)
            boxes.append([x, 100, x + 20, 120, .9])
        if frame % 17 > 1:
            x = 700 - frame * 2
            boxes.append([x, 250, x + 15, 265, .7])
        if 30 <= frame < 36:
            boxes.append([300, 400, 320, 420, .8])
        for t in tracker.step(np.array(boxes).reshape(-1, 5), IDENTITY):
            line = t.to_mot(1000, 600)
            assert len(line.split(',')) == 6
            lines.append(line + '\n')
    return ''.join(lines).encode()


def test_off_matches_frozen_prechange_bytes():
    default = frozen_stream(SkyTracker(30, 1000, 600))
    explicit_off = frozen_stream(SkyTracker(30, 1000, 600, TrackerConfig(
        continuity='off', continuity_gate_growth=100., continuity_reuse_frames=0)))
    assert default == explicit_off
    assert hashlib.sha256(default).hexdigest() == 'a7f10fb339f167d7a516ddf9c7ebbcf9484bd1948fcacef9e63afa0037ba6e38'


@pytest.mark.parametrize('fps', [9.4, 18.25, 30.])
def test_reuse_never_overlaps_observed_lifetimes(fps):
    tracker = SkyTracker(fps, 1000, 600, TrackerConfig(continuity='on'))
    tracker.frame = 10
    old = state(last_seen=6 / fps)
    candidate = state(status='tentative', last_seen=10 / fps, identity=None)
    candidate.created = old.last_seen  # Shared boundary is an observed overlap.
    tracker.tracks = [old, candidate]
    tracker.ids_created = tracker.max_simultaneous = 1
    ctx = ReentryContext(10, 10 / fps, fps, 1000, 600, IDENTITY, False, frozenset({1}))
    tracker._confirm([candidate], ctx)
    assert candidate.id == 2
    assert tracker.tracks[0] is old


def test_currently_observed_active_is_never_reused():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity='on', continuity_reuse_frames=0))
    tracker.frame = 10
    old = state(last_seen=10 / 30)
    candidate = state(status='tentative', last_seen=10 / 30, identity=None)
    tracker.tracks = [old, candidate]
    tracker.ids_created = tracker.max_simultaneous = 1
    ctx = ReentryContext(10, 10 / 30, 30, 1000, 600, IDENTITY, False, frozenset({1}))
    tracker._confirm([candidate], ctx)
    assert candidate.id == 2


def test_wider_gate_does_not_prefer_stale_over_healthy_active():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(continuity='on'))
    tracker.frame = 10
    healthy = state(0., last_seen=9 / 30)
    stale = state(1., last_seen=6 / 30, identity=2)
    pairs, _, _ = tracker._match([healthy, stale], [0], np.array([[0., 100.]]), np.array([[20., 20.]]))
    assert pairs[0][0] is healthy
