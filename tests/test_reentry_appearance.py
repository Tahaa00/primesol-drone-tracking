"""Recovery-only appearance contracts; optional real-cache baseline regression."""
from collections import deque
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from primesol.skytrack import SkyTracker, TrackerConfig, TrackState, ReentryContext
from primesol.appearance import appearance_blob

T = np.array([[1., 0, 0], [0, 1., 0]])
FRAME = np.zeros((120, 200, 3), np.uint8)


def test_off_does_not_call_embedder():
    def forbidden(*args):
        raise AssertionError('disabled appearance called')
    base = SkyTracker(30, 200, 120)
    off = SkyTracker(30, 200, 120, appearance=forbidden)
    for i in range(50):
        dets = np.array([[30+i, 30, 50+i, 50, .9]]) if i < 15 or i > 30 else np.empty((0,5))
        assert [t.to_mot() for t in base.step(dets, T)] == [t.to_mot() for t in off.step(dets, T)]


def test_appearance_cannot_change_visible_assignment_and_gallery_is_sparse():
    calls = []
    def embed(frame, box):
        calls.append(box.copy())
        return np.array([1., 0])
    cfg = TrackerConfig(appearance_weight=6, appearance_sample_s=.2, appearance_gallery_k=2)
    tracker = SkyTracker(30, 200, 120, cfg, appearance=embed)
    baseline = SkyTracker(30, 200, 120)
    for i in range(31):
        dets = np.array([[30+i, 30, 50+i, 50, .9], [130-i, 70, 150-i, 90, .9]])
        got = tracker.step(dets, T, frame_bgr=FRAME)
        assert [t.to_mot() for t in got] == [t.to_mot() for t in baseline.step(dets, T)]
    assert 6 <= len(calls) <= 10
    assert all(len(t.appearance_gallery) == 2 for t in tracker.tracks)


def state(x, time, ident=None):
    return TrackState(x=np.array([x, 40., 0, 0]), P=np.eye(4), size=np.array([20.,20.]),
                      created=time, last_seen=time, last_position=np.array([x,40.]),
                      last_velocity=np.zeros(2), track_id=ident,
                      status='lost' if ident else 'tentative', score=.9,
                      appearance_box=np.array([30.,30.,50.,50.]))


def test_bounded_cost_only_after_physical_gates_and_query_reused():
    calls = []
    def embed(*args):
        calls.append(1)
        return np.array([0.,1.])
    cfg = TrackerConfig(appearance_weight=2.)
    tracker = SkyTracker(30, 200, 120, cfg, appearance=embed)
    old, query = state(40, 0, 1), state(42, 1)
    old.appearance_gallery = deque([np.array([1., 0])])
    ctx = ReentryContext(31, 1.1, 30, 200,120,T,False,frozenset())
    tracker._appearance_frame = FRAME
    baseline = SkyTracker(30,200,120)
    assert tracker._reentry_cost(old, query, ctx) == pytest.approx(baseline._reentry_cost(old,query,ctx) + 2.)
    tracker._reentry_cost(old, query, ctx)
    assert len(calls) == 1
    query.created = -1
    assert np.isinf(tracker._reentry_cost(old, query,ctx))
    query.created = 1
    query.size *= 10
    assert np.isinf(tracker._reentry_cost(old, query,ctx))
    assert len(calls) == 1


def test_joint_reentry_can_change_but_never_overrides_gate():
    cfg = TrackerConfig(appearance_weight=2.)
    tracker = SkyTracker(30,200,120,cfg,appearance=lambda *a: np.array([0.,1.]))
    a,b,q = state(40,0,1),state(41,0,2),state(40,1)
    a.appearance_gallery = deque([np.array([1.,0])])
    b.appearance_gallery = deque([np.array([0.,1])])
    tracker.tracks = [a,b,q]
    tracker.ids_created = 2
    tracker._appearance_frame = FRAME
    ctx = ReentryContext(31,1.1,30,200,120,T,False,frozenset())
    tracker._confirm([q],ctx)
    assert q.track_id == 2
    assert list(q.appearance_gallery)[0].tolist() == [0.,1.]
    assert a in tracker.tracks
    assert all(t is not b for t in tracker.tracks)


def test_missing_gallery_and_edge_query_are_neutral():
    tracker = SkyTracker(30,200,120,TrackerConfig(appearance_weight=3),appearance=lambda *a: pytest.fail('bad crop embedded'))
    base = SkyTracker(30,200,120)
    a,q = state(40,0,1),state(42,1)
    ctx = ReentryContext(31,1.1,30,200,120,T,False,frozenset())
    assert tracker._reentry_cost(a,q,ctx) == base._reentry_cost(a,q,ctx)
    a.appearance_gallery.append(np.array([1.,0]))
    q.appearance_box[0] = 0
    assert tracker._reentry_cost(a,q,ctx) == base._reentry_cost(a,q,ctx)


def test_gallery_excludes_weak_and_clipped_observations():
    calls = []
    tracker = SkyTracker(30,200,120,TrackerConfig(appearance_weight=1, confirm_s=0),
                         appearance=lambda *a: calls.append(1) or np.array([1.,0.]))
    # Confirms at the edge, but may not seed an appearance gallery there.
    tracker.step(np.array([[0,30,20,50,.9]]),T,frame_bgr=FRAME)
    assert not calls
    tracker.step(np.array([[2,30,22,50,.2]]),T,frame_bgr=FRAME)
    assert not calls
    tracker.step(np.array([[4,30,24,50,.9]]),T,frame_bgr=FRAME)
    assert len(calls) == 1


def test_size_gate_grows_with_time_lost_only_when_enabled():
    old,query = state(40,0,1),state(42,.5)
    query.size *= 4
    base = SkyTracker(30,200,120)
    growing = SkyTracker(30,200,120,TrackerConfig(reentry_gate_growth=.5))
    ctx = ReentryContext(31,1.,30,200,120,T,False,frozenset())
    assert np.isinf(base._reentry_cost(old,query,ctx))
    assert np.isfinite(growing._reentry_cost(old,query,ctx))
    # This control must never widen the visible assignment gate.
    indices = np.array([0])
    centres, sizes = np.array([[42.,40.]]), np.array([query.size])
    assert base._match([old], indices, centres, sizes)[0] == growing._match([old], indices, centres, sizes)[0]


def test_frame_contract_and_configuration():
    with pytest.raises(ValueError,match='embedder'):
        SkyTracker(30,200,120,TrackerConfig(appearance_weight=1))
    tracker = SkyTracker(30,200,120,TrackerConfig(appearance_weight=1),appearance=lambda *a: None)
    with pytest.raises(ValueError,match='current BGR'):
        tracker.step(np.empty((0,5)),T)
    assert tracker.frame == 0
    for options in [dict(appearance_weight=-1),dict(appearance_sample_s=0),dict(appearance_gallery_k=0),dict(reentry_gate_growth=float('nan'))]:
        with pytest.raises(ValueError):
            TrackerConfig(**options)
    assert appearance_blob(FRAME,[30,30,50,50]).shape == (1,3,224,224)


@pytest.mark.parametrize('cache', sorted(Path(os.environ.get('REENTRY_TEST_CACHE','/nonexistent')).glob('*.npz')), ids=lambda p:p.stem)
def test_main_default_cache_bytes(cache, tmp_path, monkeypatch):
    """Run with REENTRY_TEST_CACHE for either practice832 or deployed cal500."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root / 'scripts'))
    import eval_idlayer
    path = tmp_path / 'original.py'
    path.write_bytes(subprocess.check_output(['git','show','b136dad:src/primesol/skytrack.py'], cwd=root))
    spec = importlib.util.spec_from_file_location('primesol.original_test_skytrack',path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    current,original = tmp_path / 'current.txt',tmp_path / 'original.txt'
    eval_idlayer.replay_cache(cache,current,TrackerConfig())
    monkeypatch.setattr(eval_idlayer,'SkyTracker',module.SkyTracker)
    eval_idlayer.replay_cache(cache,original,module.TrackerConfig())
    assert current.read_bytes() == original.read_bytes()
