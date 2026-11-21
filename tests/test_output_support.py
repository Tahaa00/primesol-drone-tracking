"""Output support is measured evidence, independent of identity association."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'),
               str(Path(__file__).resolve().parents[1] / 'scripts')]
from primesol.skytrack import SkyTracker, TrackerConfig
from eval_idlayer import IDENTITY, replay_cache
from eval_hard_output import select_training


def tracker(duration=0):
    return SkyTracker(30, 1000, 500, TrackerConfig(confirm_s=0, output_min_support_s=duration))


def step(subject, x=100):
    boxes = np.empty((0, 5)) if x is None else np.array([[x, 100, x+20, 120, .9]])
    return subject.step(boxes, IDENTITY)


def test_promotion_releases_exact_measured_boxes_and_then_streams():
    subject = tracker(3/30)
    assert step(subject, 100) == []
    assert step(subject, 102) == []
    output = step(subject, 104)
    assert [(t.frame,t.track_id) for t in output] == [(1,1),(2,1),(3,1)]
    assert [t.xyxy[0] for t in output] == [100,102,104]
    assert [t.frame for t in step(subject, 106)] == [4]
    assert all(len(t.to_mot().split(',')) == 6 for t in output)
    assert subject._output_support[1][1] is None


def test_elapsed_time_and_missed_predictions_do_not_count_as_support():
    subject = tracker(3/30)
    assert step(subject) == []
    for _ in range(3):
        assert step(subject, None) == []
    assert step(subject) == []
    assert [t.frame for t in step(subject)] == [1,5,6]


def test_short_id_is_never_emitted_and_buffer_expires():
    subject = tracker(.75)
    for _ in range(10):
        assert step(subject) == []
    for _ in range(610):
        assert step(subject, None) == []
    assert not subject._output_support


def test_default_and_explicit_zero_are_identical_and_on_keeps_same_association():
    off, zero, on = tracker(), tracker(0), tracker(.1)
    assert TrackerConfig().output_min_support_s == 0
    for x in [100,101,102,None,104,105,None,None,108,109]:
        a,b = step(off,x),step(zero,x)
        step(on,x)
        assert [t.to_mot() for t in a] == [t.to_mot() for t in b]
        assert (off.ids_created, off.reentries, off.max_simultaneous) == (
            on.ids_created, on.reentries, on.max_simultaneous)
        for first,second in zip(off.tracks,on.tracks):
            np.testing.assert_array_equal(first.x,second.x)
            np.testing.assert_array_equal(first.P,second.P)
            assert (first.track_id,first.status,first.last_seen) == (second.track_id,second.status,second.last_seen)


@pytest.mark.parametrize('value', [-1,float('nan'),float('inf')])
def test_invalid_support(value):
    with pytest.raises(ValueError, match='output_min_support_s'):
        TrackerConfig(output_min_support_s=value)


def test_replay_writes_buffered_frames_in_order_without_duplicates(tmp_path):
    cache = tmp_path/'synthetic.npz'
    np.savez(cache, frames=np.arange(1,7), boxes=np.array([[100,100,120,120]]*3),
        scores=np.full(3,.9), frame_index=np.array([1,3,5]),
        T=np.broadcast_to(IDENTITY,(6,2,3)), blind=np.zeros(6,dtype=bool),
        width=np.array(1000),height=np.array(500),n_frames=np.array(6),
        fps=np.array(30.),stab_ms=np.zeros(6))
    prediction = tmp_path/'pred.txt'
    replay_cache(cache,prediction,TrackerConfig(confirm_s=0,output_min_support_s=.1))
    lines=prediction.read_text().splitlines()
    assert [int(line.split(',')[0]) for line in lines] == [1,3,5]
    assert len(set(lines)) == 3
    replay_cache(cache,prediction,TrackerConfig(confirm_s=0,output_min_support_s=.75))
    assert prediction.read_bytes() == b''


def test_selection_rejects_mota_loss_and_ignores_held_out():
    def row(label, idf1, mota, train, held):
        return dict(label=label, scores={'a':dict(idf1=idf1,mota=mota),
            'b':dict(idf1=idf1,mota=mota), 'held':dict(idf1=held,mota=held), 'OVERALL':{}},
            training={'held':dict(idf1=train)})
    baseline = row('off', .8, .8, .8, 1)
    bad = row('bad', .9, .79, .9, 1)
    good = row('good', .81, .81, .81, 0)
    assert select_training([baseline,bad,good], ['a','b'])['label'] == 'good'
