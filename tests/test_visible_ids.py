"""Short-gap ID retention, association invariants and honest replay evidence."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"),
               str(Path(__file__).resolve().parents[1] / "scripts")]
from primesol.skytrack import SkyTracker, TrackState, TrackerConfig
from primesol.types import Track
from primesol.evaluation import load_mot
from bench_visible_ids import gap_frames, trial, UncertaintyTracker
from diagnose_visible_ids import (AssociationTrace, accumulator, replay, run,
                                  switch_events, validate_truth)


def state(identity, x, variance=9., status="active"):
    return TrackState(x=np.array([x, 200., 0., 0.]), P=np.diag([variance, variance, 100., 100.]),
                      size=np.array([20., 20.]), created=0., last_seen=.3,
                      last_position=np.array([x, 200.]), last_velocity=np.zeros(2),
                      track_id=identity, status=status)


@pytest.mark.parametrize("bad", [0, 1, "on", None, np.nan])
def test_uncertainty_mode_requires_explicit_boolean(bad):
    with pytest.raises(ValueError, match="must be bool"):
        TrackerConfig(match_uncertainty_penalty=bad)
    assert TrackerConfig().match_uncertainty_penalty is False


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("scale", [1., 2.])
def test_six_frame_dropout_no_longer_swaps_stationary_ids(seed, scale):
    retention = {}
    for mode in (False, True):
        tracker = SkyTracker(30, int(640 * scale), int(480 * scale),
                             TrackerConfig(match_uncertainty_penalty=mode))
        first, correct, observed = {}, 0, 0
        for _, _, dets, labels in gap_frames("gap_stationary", 30, seed, scale=scale):
            for out in tracker.step(dets, np.eye(2, 3)):
                index, = np.flatnonzero(np.all(dets[:, :4] == out.xyxy, axis=1))
                label = int(labels[index])
                first.setdefault(label, out.track_id)
                correct += first[label] == out.track_id
                observed += 1
        retention[mode] = correct / observed
    assert retention[False] < .8  # proves the old failure, not merely a new success
    assert retention[True] == 1.


@pytest.mark.parametrize("speed", [-60., 0., 60.])
def test_parallel_motion_keeps_initial_ids(speed):
    tracker = UncertaintyTracker(30, 640, 480)
    first = {}
    for _, _, dets, labels in gap_frames("gap_stationary", 30, 11, speed=speed):
        for out in tracker.step(dets, np.eye(2, 3)):
            i, = np.flatnonzero(np.all(dets[:, :4] == out.xyxy, axis=1))
            label = int(labels[i])
            first.setdefault(label, out.track_id)
            assert out.track_id == first[label]


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_uncertainty_competition_not_row_order_or_recent_first(order):
    tracker = UncertaintyTracker(30, 640, 480)
    tracks = [state(1, 300., 9.), state(2, 330., 900.)]
    for centre, expected in ((306., 1), (330., 2)):
        pairs, _, _ = tracker._match([tracks[i] for i in order], [0],
                                    np.array([[centre, 200.]]), np.array([[20., 20.]]))
        assert pairs[0][0].id == expected


def test_penalty_is_bounded_and_does_not_cancel_against_unmatched_cost():
    tracks = [state(1, 300., 9.), state(2, 330., 900.)]
    centres, sizes = np.array([[306., 200.]]), np.array([[20., 20.]])
    old, new = SkyTracker(30, 640, 480), UncertaintyTracker(30, 640, 480)
    a, gates_a, dummy_a = old._match_costs(tracks, [0], centres, sizes)
    b, gates_b, dummy_b = new._match_costs(tracks, [0], centres, sizes)
    np.testing.assert_array_equal(gates_a, gates_b)
    np.testing.assert_array_equal(dummy_a, dummy_b)
    assert b[0, 0] == a[0, 0]
    assert 0 < b[1, 0] - a[1, 0] < 1
    assert b[1, 0] > b[0, 0] and a[1, 0] < a[0, 0]


@pytest.mark.parametrize("case", ["equal", "unique", "invalid_tight_rival"])
def test_uninformative_or_invalid_competitors_do_not_change_costs(case):
    tracks = [state(1, 300., 9.), state(2, 310., 9.)]
    if case == "unique":
        tracks = tracks[:1]
        tracks[0].P *= 100
    if case == "invalid_tight_rival":
        tracks = [state(1, 900., .01), state(2, 310., 900.)]
    args = (tracks, [0], np.array([[306., 200.]]), np.array([[20., 20.]]))
    old = SkyTracker(30, 640, 480)._match_costs(*args)
    new = UncertaintyTracker(30, 640, 480)._match_costs(*args)
    for a, b in zip(old, new):
        np.testing.assert_array_equal(a, b)


def test_tentative_and_active_tracks_still_compete_jointly():
    tracker = UncertaintyTracker(30, 640, 480)
    tracks = [state(1, 100.), state(None, 104., status="tentative")]
    pairs, unmatched, unused = tracker._match(tracks, [0, 1],
        np.array([[101., 200.], [96., 200.]]), np.full((2, 2), 20.))
    assert {(id(t), j) for t, j in pairs} == {(id(tracks[0]), 1), (id(tracks[1]), 0)}
    assert not unmatched and not unused


@pytest.mark.parametrize("scenario", ["abrupt_turn", "right_angle_turn", "same_direction_overtake", "stop_restart"])
def test_fully_observed_motion_controls_keep_same_output(scenario):
    off, on = [trial(cls, scenario, 30., 200) for cls in (SkyTracker, UncertaintyTracker)]
    assert off["mot_sha256"] == on["mot_sha256"]


@pytest.mark.parametrize("mode", [False, True])
def test_diagnostic_cost_snapshots_do_not_change_output(mode):
    cfg = TrackerConfig(match_uncertainty_penalty=mode)
    plain = SkyTracker(30, 640, 480, cfg)
    traced = AssociationTrace(30, 640, 480, replace(cfg), trace_frames=range(1, 100))
    for _, _, dets, _ in gap_frames("gap_stationary", 30, 0):
        a, b = plain.step(dets, np.eye(2, 3)), traced.step(dets, np.eye(2, 3))
        assert [t.to_mot() for t in a] == [t.to_mot() for t in b]
    phase = traced.evidence[36][1]
    assert phase["phase"] == "high_score"
    assert len(phase["tracks"]) == 2 and len(phase["detections"]) == 1
    winner = phase["tracks"][phase["chosen"][0]["track_row"]]
    assert (winner["last_seen_frame"] == 35) == mode


@pytest.fixture(scope="module")
def cache_fixture(tmp_path_factory):
    import cv2
    root = tmp_path_factory.mktemp("visible-cache")
    videos, caches, references = root / "videos", root / "cache", root / "reference"
    seq = videos / "example"
    seq.mkdir(parents=True)
    caches.mkdir()
    references.mkdir()
    frames = list(gap_frames("gap_stationary", 30., 0))
    boxes, scores, indices, gt_lines = [], [], [], []
    writer = cv2.VideoWriter(str(seq / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30., (640, 480))
    assert writer.isOpened()
    try:
        for frame, truth, dets, _ in frames:
            boxes.extend(dets[:, :4]); scores.extend(dets[:, 4]); indices.extend([frame] * len(dets))
            gt_lines.extend(Track(i, frame, b, 1.).to_mot() + ",1,1,1" for i, b in enumerate(truth, 1))
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    finally:
        writer.release()
    (seq / "gt.txt").write_text("\n".join(gt_lines) + "\n")
    n = len(frames)
    data = dict(frames=np.arange(1, n + 1), boxes=np.asarray(boxes), scores=np.asarray(scores),
                frame_index=np.asarray(indices), T=np.tile(np.eye(2, 3), (n, 1, 1)),
                blind=np.zeros(n, dtype=bool), stab_ms=np.zeros(n), width=np.array(640),
                height=np.array(480), fps=np.array(30.), n_frames=np.array(n))
    np.savez(caches / "example.npz", **data)
    content, _, _ = replay(data, TrackerConfig())
    (references / "example.txt").write_bytes(content)
    return root, data


def test_cache_comparison_reports_real_switch_evidence_and_preserves_reference(cache_fixture, tmp_path):
    root, _ = cache_fixture
    result = run(root / "cache", root / "videos", tmp_path / "out", root / "reference", "off")
    assert result["config_off"]["edge_margin_px"] == result["config_on"]["edge_margin_px"] == 0.
    before, after = result["overall"]["off"], result["overall"]["on"]
    assert before["num_switches"] == 2 and after["num_switches"] == 0
    assert after["idf1"] > before["idf1"]
    seq = result["sequences"][0]
    assert seq["baseline_reference_byte_identical"]
    assert seq["off"]["instrumentation_byte_identical"] and seq["on"]["instrumentation_byte_identical"]
    assert {e["category"] for e in seq["off"]["switches"]} == {
        "continuous_gt_with_detection_gap", "continuous_gt_with_detector_support"}
    assert (tmp_path / "out/off/example.txt").read_bytes() == (root / "reference/example.txt").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        run(root / "cache", root / "videos", tmp_path / "out")


def test_reference_mismatch_aborts_without_writing_results(cache_fixture, tmp_path):
    root, _ = cache_fixture
    reference = tmp_path / "bad-reference"
    reference.mkdir()
    (reference / "example.txt").write_text("wrong\n")
    with pytest.raises(ValueError, match="baseline differs"):
        run(root / "cache", root / "videos", tmp_path / "out", reference)
    assert not (tmp_path / "out").exists()


def test_switch_diagnosis_distinguishes_gt_absence_from_detection_gap(cache_fixture):
    root, data = cache_fixture
    truth = load_mot(root / "videos/example/gt.txt")
    truth = truth.drop(index=[(f, 2) for f in range(31, 37)])
    content = (root / "reference/example.txt").read_bytes()
    events = switch_events(accumulator(truth, content), truth, data)
    assert next(e for e in events if e["gt_id"] == 2)["category"] == "gt_gap"


@pytest.mark.parametrize("bad", ["duplicates", "frame", "box", "empty"])
def test_invalid_truth_rejected_before_scoring(cache_fixture, bad):
    import pandas as pd
    root, data = cache_fixture
    truth = load_mot(root / "videos/example/gt.txt")
    if bad == "duplicates":
        truth = pd.concat([truth, truth.iloc[:1]])
    elif bad == "frame":
        truth = truth.rename(index={1: 10000}, level=0)
    elif bad == "box":
        truth.loc[(1, 1), "Width"] = -1
    else:
        truth = truth.iloc[:0]
    with pytest.raises(ValueError):
        validate_truth(truth, data)
