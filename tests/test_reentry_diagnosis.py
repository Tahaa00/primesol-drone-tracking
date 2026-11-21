"""Diagnostic evidence must preserve real tracker decisions and explain gates."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_reentries import DiagnosticTracker, ious, missing_cause, reuse_evidence, return_cause
from primesol.skytrack import SkyTracker, TrackState


def state(position, size=10., created=0., last_seen=1.):
    return TrackState(x=np.r_[position, 0., 0.], P=np.eye(4), size=np.full(2, size),
                      created=created, last_seen=last_seen, last_position=np.asarray(position),
                      last_velocity=np.zeros(2), track_id=1, status='lost')


@pytest.mark.parametrize('mode,reason', [('overlap', 'observed lifetimes overlap'),
                                         ('distance', 'outside distance gate'),
                                         ('size', 'outside size ratio gate'),
                                         ('valid', 'eligible for joint assignment')])
def test_evidence_uses_actual_reentry_gate_order(mode, reason):
    tracker = SkyTracker(30, 1920, 1080)
    lost = state([100., 100.])
    candidate = state([100., 100.], created=2., last_seen=2.)
    if mode == 'overlap':
        candidate.created = .5
    if mode == 'distance':
        candidate.last_position += 10000
    if mode == 'size':
        candidate.size *= 4
    evidence = reuse_evidence(tracker, lost, candidate, SimpleNamespace(time_s=2.))
    assert evidence['reason'] == reason
    assert (evidence['cost'] is None) == (mode != 'valid')
    assert evidence['gate_px'] == 140.


def test_diagnostic_subclass_preserves_outputs_through_loss_and_confirmation():
    plain, traced = SkyTracker(30, 1920, 1080), DiagnosticTracker(30, 1920, 1080)
    for frame in range(60):
        detections = np.empty((0, 5)) if 15 <= frame < 35 else np.array([[100., 100., 120., 120., .9]])
        a, b = plain.step(detections, np.eye(3)[:2]), traced.step(detections, np.eye(3)[:2])
        assert [t.to_mot() for t in a] == [t.to_mot() for t in b]
    assert traced.confirmations[-1]['assigned_id'] == 1
    assert traced.confirmations[-1]['lost_options'][0]['reason'] == 'eligible for joint assignment'


def test_missing_evidence_distinguishes_no_box_from_below_birth_score():
    no_box = {'frames_with_iou_box': 0, 'best_detector_iou': .2}
    weak = {'frames_with_iou_box': 2, 'frames_with_birth_box': 0, 'observations': []}
    assert 'detector miss' in missing_cause(no_box, 'return')
    assert '0 birth-score frames' in missing_cause(weak, 'return')
    assert ious(np.array([0., 0., 10., 10.]), []).shape == (0,)


def test_competing_id_reports_winning_and_losing_costs():
    option = dict(id=1, reason='eligible for joint assignment', distance_px=10., gate_px=100.,
                  size_ratio=1., size_ratio_gate=3., cost=2.1, threshold=2.8)
    winner = dict(option, id=5, cost=1.8)
    trace = SimpleNamespace(confirmations=[dict(frame=50, assigned_id=5,
                            lost_options=[option, winner])])
    category, cause = return_cause(dict(outcome='different_id', id_before=1,
                                      id_on_return=5, first_match=50), trace, {}, {})
    assert category == 'lower cost competing lost ID'
    assert 'cost 2.1' in cause and 'ID 5 at cost 1.800000' in cause
