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


def tie_tracker(pooling='nearest', weight=0., margin=.2):
    calls = []
    tracker = SkyTracker(30, 200, 120,
        TrackerConfig(appearance_tiebreak=dict(margin=margin, weight=weight, pooling=pooling)),
        appearance=lambda *a: calls.append(1) or np.array([0., 1.]))
    tracker._appearance_frame = FRAME
    return tracker, calls


def test_tie_is_lazy_on_visible_frames_and_single_lost_candidate():
    tracker, calls = tie_tracker()
    for i in range(40):
        tracker.step(np.array([[30,30,50,50,.9]]), T, frame_bgr=FRAME)
    assert not calls
    assert 0 < len(tracker.tracks[0].appearance_gallery) <= 5
    a, q = state(40,0,1), state(42,1)
    a.appearance_gallery = deque([lambda: pytest.fail('single candidate embedded')])
    tracker.tracks = [a,q]
    tracker._confirm([q], ReentryContext(31,1.1,30,200,120,T,False,frozenset()))
    assert q.track_id == 1
    assert not calls


@pytest.mark.parametrize('pooling', ['nearest', 'centroid'])
@pytest.mark.parametrize('weight', [0., .1, .25, .5])
def test_near_ties_use_appearance_after_gates_only(pooling, weight):
    tracker, calls = tie_tracker(pooling, weight)
    a,b,q = state(40,0,1), state(41,0,2), state(40,1)
    gallery_calls = []
    a.appearance_gallery = deque([lambda: gallery_calls.append(1) or np.array([1.,0.])])
    b.appearance_gallery = deque([np.array([0.,1.])])
    costs = np.array([[.60,.61,3.]])
    tracker._tie_costs(costs,[q],[a,b])
    assert costs[0,1] < costs[0,0]
    assert len(calls) == len(gallery_calls) == 1
    tracker._tie_costs(np.array([[.6,2.,3.]]),[state(40,1)],[a,b])
    assert len(calls) == 1
    # Impossible physical edge cannot be admitted by appearance.
    costs = np.array([[np.inf,.61,3.]])
    tracker._tie_costs(costs,[state(40,1)],[a,b])
    assert np.isinf(costs[0,0]) and len(calls) == 1


def test_nearest_gallery_and_centroid_can_disagree():
    costs = []
    for pooling in ['nearest', 'centroid']:
        tracker, _ = tie_tracker(pooling)
        a,b,q = state(40,0,1),state(41,0,2),state(40,1)
        a.appearance_gallery = deque([np.array([0.,1.]),np.array([1.,0.]),np.array([1.,0.])])
        b.appearance_gallery = deque([np.array([.6,.8])])
        c = np.array([[.6,.61,3.]])
        tracker._tie_costs(c,[q],[a,b])
        costs.append(np.argmin(c[0,:2]))
    assert costs == [0,1]


@pytest.mark.parametrize('threshold',[.25,.35])
def test_weak_revival_cannot_birth_or_bypass_physical_gate(threshold):
    tracker = SkyTracker(30,200,120,TrackerConfig(low_revive_score=threshold,confirm_s=0))
    weak = np.array([[30,30,50,50,threshold]])
    assert tracker.step(weak,T) == []
    assert tracker.ids_created == 0 and not tracker.tracks
    assert len(tracker.step(np.array([[30,30,50,50,.9]]),T)) == 1
    for _ in range(10):
        tracker.step(np.empty((0,5)),T)
    assert tracker.tracks[0].status == 'lost'
    assert tracker.step(np.array([[30,30,230,230,threshold]]),T) == []
    got = tracker.step(weak,T)
    assert len(got) == 1 and got[0].track_id == 1
    assert tracker.ids_created == 1


def test_conditional_size_gate_needs_long_gap_or_clipping():
    old,q = state(40,0,1),state(42,.5)
    q.size *= 4.18
    tracker = SkyTracker(30,200,120,TrackerConfig(revival_size_gate=5))
    ctx = ReentryContext(31,1.,30,200,120,T,False,frozenset())
    assert np.isinf(tracker._reentry_cost(old,q,ctx))
    assert np.isfinite(tracker._reentry_cost(old,q,ReentryContext(91,3.,30,200,120,T,False,frozenset())))
    q.appearance_box[0] = 0
    assert np.isfinite(tracker._reentry_cost(old,q,ctx))
    q.size *= 2
    assert np.isinf(tracker._reentry_cost(old,q,ctx))


def test_new_controls_validate_and_small_crop():
    for options in [dict(low_revive_score=.5),dict(low_revive_score=-1),
                    dict(revival_size_gate=2),dict(revival_size_gate=float('nan')),
                    dict(appearance_tiebreak=dict(margin=0,weight=.1,pooling='nearest'))]:
        with pytest.raises(ValueError):
            TrackerConfig(**options)
    assert appearance_blob(FRAME,[30,30,50,50],112).shape == (1,3,112,112)



def test_two_queries_competing_for_one_lost_id_are_ranked():
    tracker, _ = tie_tracker()
    a,q,r = state(40,0,1),state(40,1),state(41,1)
    a.appearance_gallery = deque([np.array([0.,1.])])
    q.appearance_query, r.appearance_query = np.array([1.,0.]),np.array([0.,1.])
    costs = np.array([[.6,3.,np.inf],[.61,np.inf,3.]])
    tracker._tie_costs(costs,[q,r],[a])
    assert costs[1,0] < costs[0,0]


def test_weak_joint_assignment_never_duplicates_lost_id():
    tracker = SkyTracker(30,200,120,TrackerConfig(low_revive_score=.25,confirm_s=0))
    tracker.step(np.array([[30,30,50,50,.9]]),T)
    for _ in range(10):tracker.step(np.empty((0,5)),T)
    got = tracker.step(np.array([[30,30,50,50,.3],[60,30,80,50,.3]]),T)
    assert len(got) == 1 and got[0].track_id == 1 and tracker.ids_created == 1
