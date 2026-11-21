"""Regressions for balanced optional evidence in real tracker confirmation."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from primesol.cloud_term import CloudReentryTerm
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState, ReentryContext


def state(x, created, seen, identity=None, status='tentative'):
    return TrackState(x=np.array([x, 200., 0., 0.]), P=np.diag([9., 9., 100., 100.]),
                      size=np.array([20., 10.]), created=created, last_seen=seen,
                      last_position=np.array([x, 200.]), last_velocity=np.zeros(2),
                      track_id=identity, status=status)


def confirmation(term=None, x=334):
    tracker = SkyTracker(30, 640, 480, TrackerConfig(reentry_terms=[term] if term else []))
    tracker.frame = 30
    lost, candidate = state(300, -1, 0, 1, 'lost'), state(x, .8, 1)
    tracker.tracks = [lost, candidate]
    tracker.ids_created = tracker.max_simultaneous = 1
    ctx = ReentryContext(30, 1, 30, 640, 480, np.eye(2, 3), False, frozenset())
    if term:
        term.on_lost(1, 300, 200, 0, 0, 20, 10, 0)
        term.on_frame(1, np.eye(2, 3), True, [], 640, 480)
    cost = tracker._reentry_cost(lost, candidate, ctx)
    tracker._confirm([candidate], ctx)
    return candidate.track_id, cost


def evidence(old, new, **kwargs):
    term = CloudReentryTerm(30, 640, 480, **kwargs)
    term.cloud.posterior = lambda boxes: ([1], np.tile([old, new], (len(boxes), 1)))
    return term


def test_equal_belief_does_not_turn_a_valid_reuse_into_a_birth():
    baseline_id, baseline_cost = confirmation()
    corrected_id, corrected_cost = confirmation(evidence(.5, .5))
    assert baseline_id == corrected_id == 1
    assert corrected_cost == baseline_cost
    # The old one-sided -log(P(old)) exceeds this tracker's reuse threshold.
    assert baseline_cost < 2.6 < baseline_cost - np.log(.5)


def test_positive_evidence_can_help_reuse_and_negative_evidence_can_discourage_it():
    assert confirmation(x=345)[0] == 2
    assert confirmation(evidence(.99, .01), x=345)[0] == 1
    assert confirmation(evidence(.01, .99), x=334)[0] == 2


def test_optional_evidence_cannot_reopen_a_physical_gate():
    identity, cost = confirmation(evidence(1., 0.), x=1000)
    assert identity == 2 and np.isinf(cost)


@pytest.mark.parametrize('old,new,expected', [
    (.5, .5, 0), (.9, .1, -1), (.1, .9, 1), (.6, .4, np.log(2/3)),
    (0., 0., 0.), (0., 1., 1.), (1., 0., -1.), (1e-12, 2e-12, np.log(2)),
])
def test_relative_probability_cost_is_bounded_and_numerically_finite(old, new, expected):
    term = CloudReentryTerm(30, 640, 480)
    assert term.probability_cost(old, new) == pytest.approx(expected)


def test_probability_below_old_veto_threshold_is_still_finite():
    term = evidence(5e-7, 1-5e-7)
    term.on_lost(1, 300, 200, 0, 0, 20, 10, 0)
    term.on_frame(1, np.eye(2, 3), True, [], 640, 480)
    assert term.cost(1, (334, 200, 20, 10), SimpleNamespace(t_s=1)) == 1
    assert term.new_cost((334, 200, 20, 10)) == 0


def test_missing_cloud_is_neutral():
    term = CloudReentryTerm(30, 640, 480)
    term.on_frame(1, np.eye(2, 3), False, [], 640, 480)
    assert term.cost(77, (334, 200, 20, 10), SimpleNamespace(t_s=1)) == 0


def test_other_identity_normalization_does_not_change_pairwise_evidence():
    term = CloudReentryTerm(30, 640, 480)
    assert term.probability_cost(.2, .1) == pytest.approx(term.probability_cost(.4, .2))


@pytest.mark.parametrize('limit', [-1, np.nan, np.inf])
def test_invalid_adjustment_limit(limit):
    with pytest.raises(ValueError):
        CloudReentryTerm(30, 640, 480, max_adjustment=limit)


def test_zero_adjustment_limit_is_neutral():
    term = CloudReentryTerm(30, 640, 480, max_adjustment=0)
    assert term.probability_cost(1, 0) == term.probability_cost(0, 1) == 0


def test_cloud_benchmark_has_no_effect_without_a_lost_track():
    import bench_cloud_recovery as bench
    sequence = bench.synthetic_sequence('no_loss', 10., 3)
    rows = [bench.run_sequence(sequence, variant) for variant in bench.VARIANTS]
    assert len({r['prediction_sha256'] for r in rows}) == 1
    assert all(r['return_events'] == 0 and r['wrong_reuses'] == 0 for r in rows)


def test_cloud_benchmark_defines_return_events_from_truth():
    import bench_cloud_recovery as bench
    sequence = bench.synthetic_sequence('straight_return', 10., 3)
    sequence.detections = [np.empty((0, 5)) for _ in sequence.detections]
    result = bench.run_sequence(sequence, 'off')
    assert result['return_events'] == result['missed_returns'] == 1
    assert result['same_id_returns'] == 0


def test_real_cache_runner_matches_the_same_in_memory_inputs(tmp_path):
    import bench_cloud_recovery as bench
    sequence = bench.synthetic_sequence('straight_return', 10., 3)
    cache, labels = tmp_path/'cache', tmp_path/'labels'
    cache.mkdir()
    labels.mkdir()
    n = len(sequence.detections)
    stacked = np.concatenate(sequence.detections)
    indices = np.concatenate([np.full(len(d), i+1, int) for i,d in enumerate(sequence.detections)])
    np.savez(cache/'straight_return.npz', frames=np.arange(1,n+1), boxes=stacked[:,:4],
             scores=stacked[:,4], frame_index=indices, T=sequence.transforms,
             blind=sequence.blind, width=np.array(sequence.width), height=np.array(sequence.height),
             n_frames=np.array(n), fps=np.array(sequence.fps), stab_ms=np.zeros(n))
    truth = sequence.truth.reset_index()
    truth[['X','Y']] += 1
    truth.to_csv(labels/'straight_return.txt', index=False, header=False)
    result = bench.main(['--cache-dir', str(cache), '--gt-root', str(labels),
                         '--variants', 'off', 'balanced_full', '--out', str(tmp_path/'out')])
    for row in result['runs']:
        reference = bench.run_sequence(sequence, row['variant'])
        for key in (*bench.COUNTS, 'idf1', 'mota', 'prediction_sha256'):
            assert row[key] == reference[key]
        assert row['provenance']['cache_sha256']
        assert row['provenance']['gt_sha256']
    assert result['protocol']['kind'] == 'real_cache'
