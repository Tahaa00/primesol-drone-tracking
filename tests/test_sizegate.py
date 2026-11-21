"""Capped re-entry gates, legacy compatibility and frozen six-column MOT."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState


def cost(ratio, gap, **config):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(**config))
    def state(size, created, seen):
        return TrackState(x=np.array([200., 200., 0., 0.]), P=np.eye(4),
                          size=np.array(size, dtype=float), created=created, last_seen=seen,
                          last_position=np.array([200., 200.]), last_velocity=np.zeros(2))
    return tracker._reentry_cost(state([20, 20], -1, 0),
                                state([20 * ratio, 20], gap / 2, gap),
                                SimpleNamespace(time_s=gap))


@pytest.mark.parametrize('gap,ratio,allowed', [(0.1, 3.2, False), (2., 4.7, True),
                                              (20., 6.01, False), (20., 5.99, True)])
def test_linear_growth_and_absolute_cap(gap, ratio, allowed):
    result = cost(ratio, gap, reentry_size_gate_mode='growing',
                  reentry_gate_growth=.6, reentry_size_gate_max=6.)
    assert bool(np.isfinite(result)) == allowed


def test_gate_does_not_change_accepted_pair_cost():
    assert cost(2., 2.) == cost(2., 2., reentry_size_gate_mode='growing', reentry_gate_growth=.6)
    assert np.isinf(cost(4., 2.))
    assert np.isinf(cost(4., 2., reentry_size_gate_mode='growing'))  # zero growth


def test_fixed_preserves_legacy_sqrt_growth():
    assert np.isfinite(cost(5.9, 4., reentry_gate_growth=.5))
    assert np.isinf(cost(6.1, 4., reentry_gate_growth=.5))
    # New cap is ignored by the legacy mode.
    assert np.isfinite(cost(7., 9., reentry_gate_growth=.5, reentry_size_gate_max=5.))


@pytest.mark.parametrize('kwargs', [dict(reentry_size_gate_mode='bad'),
    dict(reentry_size_gate_max=float('nan')), dict(reentry_size_gate_max=float('inf')),
    dict(reentry_size_gate_max=1), dict(reentry_size_gate_mode='growing', reentry_size_gate_max=2),
    dict(reentry_gate_growth=-1)])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)


def frozen_replay(cfg):
    tracker = SkyTracker(30, 1000, 600, cfg)
    lines = []
    for i in range(240):
        boxes = []
        if i < 50 or 110 <= i < 170 or i >= 220:
            size = 20 if i < 110 else 80
            x = 900 + (i % 50)
            boxes.append([x-size/2, 200-size/2, x+size/2, 200+size/2, .9])
        boxes.append([290, 390, 310, 410, .9])
        for track in tracker.step(np.asarray(boxes), np.eye(3)[:2], False):
            line = track.to_mot(1000, 600)
            if line:
                assert len(line.split(',')) == 6
                lines.append(line + '\n')
    return ''.join(lines).encode()


def test_flag_off_mot_matches_frozen_prechange_default():
    output = frozen_replay(TrackerConfig())
    assert output == frozen_replay(TrackerConfig(reentry_size_gate_mode='fixed'))
    # Captured from d7bdf47 before editing skytrack.py, independent of new defaults.
    assert hashlib.sha256(output).hexdigest() == '94c9258339bb376c525c22f91677f39cd90f62bd3ce3a19b7c4ad5c1355d5c78'


def test_growth_accepts_above_three_before_reaching_cap():
    assert np.isinf(cost(3.5, 1.))
    assert np.isfinite(cost(3.5, 1., reentry_size_gate_mode='growing',
                            reentry_gate_growth=.3, reentry_size_gate_max=5.))


def test_revival_cannot_override_growing_cap():
    assert np.isinf(cost(5.5, 4., reentry_size_gate_mode='growing',
                         reentry_gate_growth=.6, reentry_size_gate_max=5., revival_size_gate=8.))


def test_growing_gate_reuses_id_through_step():
    def replay(mode):
        tracker = SkyTracker(30, 1000, 600, TrackerConfig(
            reentry_size_gate_mode=mode, reentry_gate_growth=.6 if mode == "growing" else 0.,
            reentry_size_gate_max=5.))
        first, returned = set(), set()
        for frame in range(100):
            boxes = [[190, 190, 210, 210, .9]] if frame < 20 else (
                [[160, 190, 240, 210, .9]] if frame >= 50 else [])
            for track in tracker.step(np.asarray(boxes).reshape(-1, 5), np.eye(3)[:2], False):
                (first if frame < 20 else returned).add(track.track_id)
        return first, returned
    assert replay('growing') == ({1}, {1})
    assert replay('fixed') == ({1}, {2})
