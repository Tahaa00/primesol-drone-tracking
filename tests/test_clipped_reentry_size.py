"""Size evidence for partly visible boxes when an ID returns to an image edge."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState


def replay(exit_box, return_box, **options):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(**options))
    before, after = set(), set()
    for frame in range(85):
        boxes = [exit_box] if frame < 20 else [return_box] if frame >= 60 else []
        for track in tracker.step(np.asarray(boxes, dtype=float).reshape(-1, 5), np.eye(3)[:2]):
            (before if frame < 20 else after).add(track.track_id)
    assert len(before) == len(after) == 1
    return before == after


@pytest.mark.parametrize('exit_box,return_box', [
    ([904, 272, 1000, 320, .9], [990, 272, 1000, 320, .9]),
    ([0, 272, 96, 320, .9], [0, 272, 10, 320, .9]),
    ([450, 0, 510, 96, .9], [450, 0, 510, 10, .9]),
    ([450, 504, 510, 600, .9], [450, 590, 510, 600, .9]),
])
def test_same_edge_reuses_id_only_when_enabled(exit_box, return_box):
    assert not replay(exit_box, return_box)
    assert not replay(exit_box, return_box, clipped_reentry_size=False)
    assert replay(exit_box, return_box, clipped_reentry_size=True)


def test_reentry_still_rejects_change_along_the_uncut_axis():
    assert not replay([904, 250, 1000, 346, .9], [990, 290, 1000, 300, .9],
                      clipped_reentry_size=True)


def state(size, created, seen, **fields):
    return TrackState(x=np.array([200., 200., 0., 0.]), P=np.eye(4),
                      size=np.asarray(size, dtype=float), created=created, last_seen=seen,
                      last_position=np.array([200., 200.]), last_velocity=np.zeros(2), **fields)


@pytest.mark.parametrize('exits,entries,last,full_size,old_size,new_size', [
    (['left'], ['right'], ['right'], None, [96, 48], [10, 48]),
    (['right'], ['right'], [], None, [96, 48], [10, 48]),
    (['top', 'right'], ['top', 'right'], ['top', 'right'], None, [96, 48], [10, 48]),
    (['right'], ['right'], ['right'], [10, 48], [96, 48], [10, 48]),
    (['right'], ['right'], ['right'], None, [10, 48], [96, 48]),
])
def test_other_size_contradictions_remain_vetoes(exits, entries, last, full_size, old_size, new_size):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(clipped_reentry_size=True))
    lost = state(old_size, -1, 0, exit_edges=frozenset(exits))
    candidate = state(new_size, .9, 1, entry_edges=frozenset(entries), last_edges=frozenset(last),
                      full_size=None if full_size is None else np.asarray(full_size, dtype=float))
    assert np.isinf(tracker._reentry_cost(lost, candidate, SimpleNamespace(time_s=1)))
