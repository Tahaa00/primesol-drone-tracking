"""Motion history must help ambiguous matches without hard-gating real turns."""
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import primesol.skytrack as sky
from primesol.skytrack import SkyTracker, TrackerConfig, TrackState
import bench_kalman_hungarian as audit
from bench_crossing_motion import MotionHistoryTracker, run_trial


def history_track(fps=30, velocity=(80., -20.)):
    velocity = np.array(velocity)
    tracker = MotionHistoryTracker(fps, 1920, 1080)
    n = int(np.ceil(.6 * fps))
    origin = np.array([300., 400.])
    observations = [{"time_s": i / fps, "centre": origin + velocity * i / fps,
                     "motion_reliable": True} for i in range(n)]
    last = observations[-1]
    track = TrackState(x=np.r_[last["centre"], velocity],
                       P=np.diag([9., 9., 100., 100.]), size=np.array([20., 20.]),
                       created=0., last_seen=last["time_s"],
                       last_position=last["centre"].copy(), last_velocity=velocity.copy(),
                       track_id=1, status="active", history=deque(observations))
    tracker.frame = n
    return tracker, track, origin, velocity


@pytest.mark.parametrize("fps", [9.4, 18.25, 30., 60.])
def test_history_prediction_uses_seconds_and_observed_positions(fps):
    tracker, track, origin, velocity = history_track(fps)
    # A corrupted Kalman velocity must not change the independent history fit.
    track.x[2:] = [-200, 150]
    prediction, scale, strength = tracker._history_prediction(track)
    np.testing.assert_allclose(prediction, origin + velocity * tracker.frame / fps, atol=1e-9)
    assert scale > 3 and strength == pytest.approx(1)


def test_ambiguous_observations_do_not_overwrite_reliable_direction():
    tracker, track, origin, velocity = history_track()
    for _ in range(4):
        now = tracker.frame / tracker.fps
        track.history.append({"time_s": now, "centre": origin - velocity * now,
                              "motion_reliable": False})
        track.last_seen = now
        tracker.frame += 1
    prediction, _, strength = tracker._history_prediction(track)
    np.testing.assert_allclose(prediction, origin + velocity * tracker.frame / tracker.fps, atol=1e-9)
    assert strength == pytest.approx(1)


def test_curved_history_has_less_confidence_than_a_straight_path():
    tracker, track, _, _ = history_track()
    straight = tracker._history_prediction(track)[2]
    for i, observation in enumerate(track.history):
        observation["centre"] += [0., 15 * (-1) ** i]
    assert tracker._history_prediction(track)[2] < straight / 2


def test_short_or_stationary_history_cannot_force_a_direction():
    tracker, track, _, _ = history_track(velocity=(0., 0.))
    assert tracker._history_prediction(track)[2] == 0
    track.history = deque(list(track.history)[-2:])
    assert tracker._history_prediction(track) is None
    track.history.clear()
    assert tracker._history_prediction(track) is None


def test_blind_camera_frame_disables_motion_evidence_and_history_updates():
    tracker, track, _, _ = history_track()
    tracker.tracks = [track]
    centre = track.x[:2]
    tracker.step(np.array([[*(centre - 10), *(centre + 10), .9]]),
                 np.eye(3)[:2], blind=True)
    assert tracker._history_prediction(track) is None
    assert not track.history[-1]["motion_reliable"]
    tracker.step(np.array([[*(centre - 10), *(centre + 10), .9]]),
                 np.eye(3)[:2], blind=False)
    assert track.history[-1]["motion_reliable"]


@pytest.mark.parametrize("kwargs", [
    {"match_motion_weight": -1}, {"match_motion_weight": np.nan},
    {"match_motion_weight": np.inf}, {"match_motion_window_s": 0},
    {"match_motion_window_s": -1}, {"match_motion_window_s": np.nan},
])
def test_invalid_motion_configuration(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)


def test_isolated_gated_match_cost_is_unchanged(monkeypatch):
    tracker, track, origin, velocity = history_track()
    prediction = origin + velocity * tracker.frame / tracker.fps
    track.x[:2] = prediction
    matrices, solve = [], sky.linear_sum_assignment
    def capture(matrix):
        matrices.append(matrix.copy())
        return solve(matrix)
    monkeypatch.setattr(sky, "linear_sum_assignment", capture)
    tracker._match([track], [0], prediction[None] + [2., 1.], np.array([[20., 20.]]))
    tracker.cfg = replace(tracker.cfg, match_motion_weight=0)
    tracker._match([track], [0], prediction[None] + [2., 1.], np.array([[20., 20.]]))
    np.testing.assert_array_equal(matrices[0], matrices[1])


def test_history_never_reopens_a_failed_position_gate():
    tracker, track, origin, velocity = history_track()
    prediction = origin + velocity * tracker.frame / tracker.fps
    track.x[:2] = [1000., 1000.]
    pairs, unmatched, unused = tracker._match(
        [track], [0], prediction[None], np.array([[20., 20.]]))
    assert not pairs and unmatched == [track] and unused == [0]


def test_overlapping_measurements_are_emitted_but_not_trusted_for_history():
    tracker = MotionHistoryTracker(30, 1000, 600, TrackerConfig(confirm_s=0))
    def boxes(x1, x2):
        return np.array([[x1-10, 190, x1+10, 210, .9],
                         [x2-10, 190, x2+10, 210, .9]])
    tracker.step(boxes(200, 235), np.eye(3)[:2])
    assert all(t.history[-1]["motion_reliable"] for t in tracker.tracks)
    output = tracker.step(boxes(205, 220), np.eye(3)[:2])
    assert len(output) == 2
    assert all(not t.history[-1]["motion_reliable"] for t in tracker.tracks)
    assert {t.track_id for t in output} == {1, 2}


def test_one_measurement_near_two_predictions_is_not_reliable_motion():
    tracker = MotionHistoryTracker(30, 1000, 600, TrackerConfig(confirm_s=0))
    tracker.step(np.array([[190, 190, 210, 210, .9], [215, 190, 235, 210, .9]]),
                 np.eye(3)[:2])
    output = tracker.step(np.array([[203, 190, 223, 210, .9]]), np.eye(3)[:2])
    observed = next(t for t in tracker.tracks if t.id == output[0].track_id)
    assert not observed.history[-1]["motion_reliable"]


def test_reproduced_noisy_crossing_keeps_both_original_ids(monkeypatch):
    monkeypatch.setattr(audit, "SkyTracker", MotionHistoryTracker)
    result = audit.sequence_trial("crossing", 30., 8)
    assert result["initial_id_retention"] == 1
    assert result["num_switches"] == 0
    assert result["ids_created"] == 2


@pytest.mark.parametrize("scenario", ["right_angle_turn", "stop_restart", "abrupt_turn"])
@pytest.mark.parametrize("fps", [9.4, 18.25, 30.])
def test_isolated_turns_and_stops_keep_identity(scenario, fps):
    row = run_trial(MotionHistoryTracker, scenario, fps, 8)
    assert row["initial_id_retention"] == 1
    assert row["num_switches"] == 0
    assert row["ids_created"] == 2


@pytest.mark.parametrize("scenario", audit.SCENARIOS)
def test_zero_weight_reproduces_published_baseline(scenario, monkeypatch):
    class BaselineMode(SkyTracker):
        def __init__(self, fps, width, height, cfg=None):
            super().__init__(fps, width, height,
                             replace(cfg or TrackerConfig(), match_motion_weight=0))
    monkeypatch.setattr(audit, "SkyTracker", BaselineMode)
    old = json.loads((ROOT / "docs/archive/kalman_hungarian_results.json").read_text())
    expected = next(r for r in old["tracking_runs"]
                    if r["scenario"] == scenario and r["fps"] == 30 and r["seed"] == 8)
    assert audit.sequence_trial(scenario, 30., 8) == expected
