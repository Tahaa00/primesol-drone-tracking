"""Opt-in birth guarding and fixed pre-change MOT regression evidence."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from primesol.skytrack import SkyTracker, TrackerConfig

T = np.eye(3)[:2]


def sample(x, y=100, score=.9):
    return [x - 10, y - 10, x + 10, y + 10, score]


def step(tracker, boxes=(), transform=T):
    return tracker.step(np.array(boxes, dtype=float).reshape(-1, 5), transform)


def frozen_sequence(cls=SkyTracker, cfg=None):
    tracker = cls(30, 1000, 600, cfg)
    rows = []
    for f in range(210):
        boxes = []
        if f < 30 or 65 <= f < 100 or 130 <= f < 133 or f >= 165:
            boxes.append(sample(100 + f * 1.2))
        boxes.append(sample(700, 400, .9 if f % 7 else .2))
        if f % 11 == 0:
            boxes.append(sample(101 + f * 1.2, score=.6))
        rows.extend(t.to_mot(1000, 600) + '\n' for t in step(tracker, boxes))
    return ''.join(rows).encode()


def test_off_is_frozen_pre_change_bytes():
    # SHA256 measured from the unmodified d7bdf47 tracker on this sequence.
    expected = 'e223df401e3174c3a5a46a12e38eb029ed917a5bc061a0d34b2ae49a293b61e1'
    assert hashlib.sha256(frozen_sequence()).hexdigest() == expected
    assert frozen_sequence(cfg=TrackerConfig(birth_guard='off')) == frozen_sequence()
    assert frozen_sequence(cfg=TrackerConfig(birth_guard='off', birth_guard_motion_boxes=.2)) == frozen_sequence()


@pytest.mark.parametrize('fps', [10, 30])
@pytest.mark.parametrize('mode', ['image', 'sky', 'both'])
def test_static_over_one_second_never_births(fps, mode):
    tracker = SkyTracker(fps, 1000, 600, TrackerConfig(birth_guard='on'))
    for f in range(2 * fps):
        transform = T.copy()
        x = 200.
        if mode == 'image':
            transform[0, 2] = f
        if mode == 'sky':
            x -= f
            transform[0, 2] = f
        assert not step(tracker, [sample(x)], transform)
    assert tracker.ids_created == 0


def test_moving_birth_and_single_frame_lost_reuse():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on'))
    emitted = []
    for f in range(20):
        emitted += step(tracker, [sample(100 + f)])
    assert {t.track_id for t in emitted} == {1}
    # New moving births retain ordinary current-frame-only emission.
    assert emitted[0].frame == 4  # displacement must exceed .1 boxes
    for _ in range(30):
        step(tracker)
    reused = step(tracker, [sample(122)])
    assert [(t.frame, t.track_id) for t in reused] == [(51, 1)]
    assert tracker.ids_created == 1 and tracker.reentries == 1
    assert all(len(t.to_mot(1000, 600).split(',')) == 6 for t in reused)


def test_short_tentative_backfills_only_when_lost_becomes_available():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on', active_miss_s=.04))
    for f in range(20):
        step(tracker, [sample(100 + f)])
    # Tight active gate forces a separate tentative while the old ID is active.
    tracker.cfg.match_gate = .01
    assert not step(tracker, [sample(125)])
    tracker.cfg.match_gate = 3.5
    result = step(tracker, [sample(126)])
    assert [(t.frame, t.track_id) for t in result] == [(21, 1), (22, 1)]
    assert tracker.ids_created == 1
    assert [t.frame for t in step(tracker, [sample(127)])] == [23]


def test_short_unmatched_tentative_cannot_birth_or_bypass_size_gate():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on'))
    for f in range(20):
        step(tracker, [sample(100 + f)])
    for _ in range(30):
        step(tracker)
    assert not step(tracker, [[80, 80, 240, 240, .9]])
    assert tracker.ids_created == 1 and tracker.reentries == 0


@pytest.mark.parametrize('values', [dict(birth_guard='yes'), dict(birth_guard_motion_boxes=-1),
                                    dict(birth_guard_motion_boxes=float('nan'))])
def test_validation(values):
    with pytest.raises(ValueError):
        TrackerConfig(**values)


def test_branch_jitter_stays_unconfirmed_then_motion_releases_birth():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on'))
    for f in range(45):
        assert not step(tracker, [sample(200 + .1 * (-1) ** f)])
    rows = []
    for f in range(10):
        rows += step(tracker, [sample(200 + f)])
    assert rows and tracker.ids_created == 1
    assert rows[0].frame >= 46


def test_short_candidates_share_one_lost_id_exclusively():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on'))
    for f in range(20):
        step(tracker, [sample(100 + f)])
    for _ in range(30):
        step(tracker)
    returned = step(tracker, [sample(110), sample(135)])
    assert len(returned) == 1
    assert returned[0].track_id == 1
    assert tracker.reentries == 1 and tracker.ids_created == 1


def test_old_motion_cannot_license_birth_after_one_static_second():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth_guard='on'))
    # Move while confidence is insufficient to confirm a new ID.
    assert not step(tracker, [sample(100)])
    for f in range(3):
        assert not step(tracker, [sample(103 + f, score=.2)])
    for _ in range(40):
        assert not step(tracker, [sample(105, score=.2)])
    for _ in range(12):
        assert not step(tracker, [sample(105)])
    assert tracker.ids_created == 0
