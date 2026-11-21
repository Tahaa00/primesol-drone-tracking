"""Independent mathematical and combinatorial checks; no detector or videos."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import primesol.skytrack as sky
from primesol.skytrack import ReentryContext, SkyTracker, TrackState, TrackerConfig


def state(x=(100., 200., 30., -15.), identity=1):
    return TrackState(
        x=np.array(x, dtype=float), P=np.diag([9., 9., 100., 100.]),
        size=np.array([20., 20.]), created=0., last_seen=0.,
        last_position=np.array(x[:2], dtype=float),
        last_velocity=np.array(x[2:], dtype=float),
        track_id=identity, status="active",
    )


def exhaustive_minimum(matrix):
    """Enumerate all finite, distinct-column assignments, without a solver."""
    options = [np.flatnonzero(np.isfinite(row)) for row in matrix]
    return min(sum(matrix[r, c] for r, c in enumerate(columns))
               for columns in product(*options)
               if len(set(columns)) == len(columns))


@pytest.mark.parametrize("fps", [10, 20, 30, 60, 120])
def test_active_prediction_is_independent_of_time_partition(fps):
    reference, actual = state(), state()
    SkyTracker(1, 1920, 1080)._predict(reference, 1., False)
    tracker = SkyTracker(fps, 1920, 1080)
    for frame in range(fps):
        tracker._predict(actual, (frame + 1) / fps, False)
    np.testing.assert_allclose(actual.x, [130., 185., 30., -15.], atol=1e-10)
    np.testing.assert_allclose(actual.x, reference.x, atol=1e-10)
    np.testing.assert_allclose(actual.P, reference.P, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("fps", [10, 30, 120])
def test_lost_mean_matches_continuous_exponential_decay(fps):
    tracker, track = SkyTracker(fps, 1920, 1080), state()
    track.status = "lost"
    tau = tracker.cfg.velocity_decay_s
    initial = track.x.copy()
    for frame in range(2 * fps):
        tracker._predict(track, (frame + 1) / fps, False)
    expected = np.r_[initial[:2] + initial[2:] * tau * (1 - np.exp(-2 / tau)),
                     initial[2:] * np.exp(-2 / tau)]
    np.testing.assert_allclose(track.x, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_update_matches_independent_information_form(seed):
    rng = np.random.default_rng(seed)
    tracker, track = SkyTracker(30, 1920, 1080), state()
    A = rng.normal(size=(4, 4))
    track.P = A @ A.T + np.eye(4)
    track.x = rng.normal(size=4)
    prior_P, prior_x = track.P.copy(), track.x.copy()
    z = rng.normal(size=2)
    H = np.eye(4)[:2]
    precision_R = np.eye(2) / 9  # default 0.15 * 20-pixel box, squared
    precision = np.linalg.inv(prior_P) + H.T @ precision_R @ H
    expected_P = np.linalg.inv(precision)
    expected_x = np.linalg.solve(
        precision, np.linalg.solve(prior_P, prior_x) + H.T @ precision_R @ z)
    tracker._observe(track, z, track.size.copy(), np.r_[z - 10, z + 10], .9, 1.)
    np.testing.assert_allclose(track.x, expected_x, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(track.P, expected_P, rtol=1e-11, atol=1e-11)
    assert np.linalg.eigvalsh(prior_P - track.P).min() > -1e-10


def test_blind_prediction_increases_uncertainty_without_biasing_mean():
    tracker = SkyTracker(30, 1920, 1080)
    clear, blind = state(), state()
    tracker._predict(clear, 1 / 30, False)
    tracker._predict(blind, 1 / 30, True)
    np.testing.assert_array_equal(clear.x, blind.x)
    assert np.linalg.eigvalsh(blind.P - clear.P).min() > 0


def test_covariance_remains_symmetric_positive_under_long_dropout_sequence():
    rng = np.random.default_rng(52)
    tracker, track = SkyTracker(30, 1920, 1080), state()
    for frame in range(1, 2001):
        now = frame / 30
        track.status = "lost" if frame % 90 > 60 else "active"
        tracker._predict(track, now, blind=frame % 11 == 0)
        if track.status == "active" and frame % 7:
            z = np.array([100., 200.]) + [30 * now, -15 * now] + rng.normal(0, 3, 2)
            tracker._observe(track, z, np.array([20., 20.]), np.r_[z - 10, z + 10], .9, now)
        assert np.isfinite(track.x).all() and np.isfinite(track.P).all()
        np.testing.assert_allclose(track.P, track.P.T, atol=1e-8)
        assert np.linalg.eigvalsh(track.P).min() >= -1e-8


@pytest.mark.parametrize("n,m", [(1, 1), (2, 3), (3, 2), (4, 4), (4, 0), (0, 4)])
def test_frame_assignment_matches_exhaustive_optimum(n, m, monkeypatch):
    solve = sky.linear_sum_assignment
    matrices = []
    def capture(matrix):
        matrices.append(matrix.copy())
        return solve(matrix)
    monkeypatch.setattr(sky, "linear_sum_assignment", capture)
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        tracker = SkyTracker(30, 1920, 1080)
        tracks = [state((*rng.uniform(0, 20, 2), 0., 0.), i + 1) for i in range(n)]
        centres, sizes = rng.uniform(0, 20, (m + 2, 2)), rng.uniform(8, 65, (m + 2, 2))
        indices = rng.permutation(np.arange(1, m + 1))
        pairs, unmatched, unused = tracker._match(tracks, indices, centres, sizes)
        rows = {id(t): i for i, t in enumerate(tracks)}
        chosen = {rows[id(t)]: list(indices).index(j) for t, j in pairs}
        assert len({id(t) for t, _ in pairs}) == len(pairs)
        assert len({j for _, j in pairs}) == len(pairs)
        assert set(chosen) | {rows[id(t)] for t in unmatched} == set(range(n))
        assert {j for _, j in pairs} | set(unused) == set(indices)
        assert not ({j for _, j in pairs} & set(unused))
        if n and m:
            matrix = matrices[-1]
            cost = sum(matrix[row, chosen.get(row, m + row)] for row in range(n))
            assert cost == pytest.approx(exhaustive_minimum(matrix), abs=1e-10)


def test_joint_assignment_avoids_a_greedy_nearest_neighbour_trap():
    tracker = SkyTracker(30, 1920, 1080)
    tracks = [state((100., 200., 0., 0.), 1), state((104., 200., 0., 0.), 2)]
    centres = np.array([[101., 200.], [96., 200.]])
    pairs, unmatched, unused = tracker._match(tracks, [0, 1], centres, np.full((2, 2), 20.))
    assert {(t.id, j) for t, j in pairs} == {(1, 1), (2, 0)}
    assert not unmatched and not unused


@pytest.mark.parametrize("ratio,accepted", [(.999, True), (1., True), (1.001, False)])
def test_position_gate_boundary(ratio, accepted):
    tracker, track = SkyTracker(30, 1920, 1080), state()
    track.P[:2, :2] = np.eye(2) * 7  # 7 + measurement variance 9 = 16
    centre = track.x[:2] + [14 * ratio, 0]  # 3.5 standard deviations
    pairs, unmatched, unused = tracker._match([track], [0], centre[None], np.array([[20., 20.]]))
    assert bool(pairs) == accepted
    assert bool(unmatched) == bool(unused) == (not accepted)


@pytest.mark.parametrize("ratio,accepted", [(2.999, True), (3., True), (3.001, False)])
def test_size_gate_boundary(ratio, accepted):
    tracker, track = SkyTracker(30, 1920, 1080), state()
    pairs, unmatched, unused = tracker._match(
        [track], [0], track.x[None, :2], np.array([[20., 20.]]) * ratio)
    assert bool(pairs) == accepted
    assert bool(unmatched) == bool(unused) == (not accepted)


@pytest.mark.parametrize("seed", range(20))
def test_reentry_assignment_matches_exhaustive_optimum(seed, monkeypatch):
    tracker = SkyTracker(30, 1920, 1080)
    lost = [state(identity=i + 1) for i in range(3)]
    for track in lost:
        track.status = "lost"
    candidates = [state(identity=None) for _ in range(4)]
    costs = np.random.default_rng(seed).uniform(0, 4, (4, 3))
    costs[0, 0] = np.inf
    rows, cols = {id(t): i for i, t in enumerate(candidates)}, {id(t): j for j, t in enumerate(lost)}
    monkeypatch.setattr(tracker, "_reentry_cost", lambda previous, candidate, ctx: costs[rows[id(candidate)], cols[id(previous)]])
    solve, captured = sky.linear_sum_assignment, []
    def capture(matrix):
        captured.append(matrix.copy())
        return solve(matrix)
    monkeypatch.setattr(sky, "linear_sum_assignment", capture)
    tracker.tracks = lost + candidates
    tracker.ids_created = tracker.max_simultaneous = 3
    ctx = ReentryContext(30, 1., 30., 1920, 1080, np.eye(3)[:2], False, frozenset())
    tracker._confirm(candidates, ctx)
    matrix = captured[0]
    chosen = [t.id - 1 if t.id <= 3 else 3 + i for i, t in enumerate(candidates)]
    actual = sum(matrix[i, j] for i, j in enumerate(chosen))
    assert actual == pytest.approx(exhaustive_minimum(matrix), abs=1e-10)
    assert len({t.id for t in candidates}) == len(candidates)
    assert all(t.status == "active" for t in candidates)


def test_kalman_reduces_constant_velocity_measurement_noise():
    rng = np.random.default_rng(99)
    tracker, track = SkyTracker(30, 1920, 1080), state()
    raw, filtered = [], []
    for frame in range(1, 601):
        now = frame / 30
        truth = np.array([100. + 30 * now, 200. - 15 * now])
        observation = truth + rng.normal(0, 3, 2)
        tracker._predict(track, now, False)
        tracker._observe(track, observation, track.size.copy(),
                         np.r_[observation - 10, observation + 10], .9, now)
        if frame > 30:
            raw.append(np.sum((observation - truth) ** 2))
            filtered.append(np.sum((track.x[:2] - truth) ** 2))
    assert np.mean(filtered) < np.mean(raw)
