"""Synthetic, seconds-based ID tests; no detector, images or videos required."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.skytrack import ReentryTerm, SkyTracker, TrackerConfig


IDENTITY = np.array([[1., 0., 0.], [0., 1., 0.]])
FPS = [9.4, 18.25, 30.0]


def detection(x, y=200, size=20, score=.9):
    return [x - size / 2, y - size / 2, x + size / 2, y + size / 2, score]


def step(tracker, boxes=(), T=IDENTITY, blind=False):
    tracks = tracker.step(np.asarray(boxes, dtype=float).reshape(-1, 5), T, blind)
    keys = [(t.frame, t.track_id) for t in tracks]
    assert len(keys) == len(set(keys))
    return tracks


def advance(tracker, seconds, fn):
    output = []
    for i in range(int(np.ceil(seconds * tracker.fps))):
        output.extend(step(tracker, fn(i / tracker.fps)))
    return output


@pytest.mark.parametrize("fps", FPS)
def test_exit_right_and_return_after_two_seconds(fps):
    tracker = SkyTracker(fps, 1000, 600)
    first = advance(tracker, 1, lambda t: [detection(880 + 100 * t)])
    identity = first[-1].track_id
    assert not advance(tracker, 2, lambda t: [])
    returned = advance(tracker, .6, lambda t: [detection(980 - 100 * t)])
    assert {t.track_id for t in returned} == {identity}
    assert tracker.ids_created == 1
    assert tracker.reentries == 1


@pytest.mark.parametrize("fps", FPS)
def test_return_while_second_drone_stays_visible(fps):
    tracker = SkyTracker(fps, 1000, 600)
    first = advance(tracker, 1, lambda t: [detection(880 + 100 * t), detection(300, 400)])
    right_id = next(t.track_id for t in first if t.xyxy[0] > 800)
    stationary_id = next(t.track_id for t in first if t.xyxy[0] < 400)
    gap = advance(tracker, 2, lambda t: [detection(300, 400)])
    assert {t.track_id for t in gap} == {stationary_id}
    returned = advance(tracker, .6, lambda t: [detection(980 - 100 * t), detection(300, 400)])
    assert {t.track_id for t in returned if t.xyxy[0] > 800} == {right_id}
    assert {t.track_id for t in returned if t.xyxy[0] < 400} == {stationary_id}
    assert tracker.ids_created == 2


@pytest.mark.parametrize("fps", FPS)
def test_new_distant_drone_does_not_steal_lost_id(fps):
    tracker = SkyTracker(fps, 1000, 600)
    first = advance(tracker, .5, lambda t: [detection(980)])
    advance(tracker, 2, lambda t: [])
    new = advance(tracker, .5, lambda t: [detection(40)])
    assert {t.track_id for t in first}.isdisjoint(t.track_id for t in new)
    assert tracker.ids_created == 2
    assert tracker.reentries == 0


def test_camera_pan_fifteen_pixels_per_frame():
    tracker = SkyTracker(30, 1920, 1080)
    identities = set()
    for i in range(75):
        T = IDENTITY.copy()
        T[0, 2] = 15 * i
        output = step(tracker, [detection(1600 - 15 * i)], T)
        identities.update(t.track_id for t in output)
        for t in output:
            assert np.mean(t.xyxy[[0, 2]]) == pytest.approx(1600 - 15 * i)
    assert identities == {1}
    assert tracker.tracks[0].x[:2] == pytest.approx([1600, 200])


@pytest.mark.parametrize("fps", FPS)
def test_eight_drones_no_merging_or_duplicate_ids(fps):
    tracker = SkyTracker(fps, 1920, 1200)
    identities = set()
    for i in range(int(fps * 3)):
        t = i / fps
        boxes = [detection(150 + 200 * j + 30 * t, 200 + 60 * (j % 2)) for j in range(8)]
        # Detection ordering must not determine IDs on subsequent frames.
        output = step(tracker, boxes if i % 2 else list(reversed(boxes)))
        if i / fps > .5:
            assert len(output) == 8
        identities.update(t.track_id for t in output)
    assert len(identities) == tracker.ids_created == 8
    assert tracker.max_simultaneous == 8


def test_low_score_recovers_active_but_cannot_birth_default():
    tracker = SkyTracker(30, 1000, 600)
    assert not advance(tracker, .5, lambda t: [detection(200, score=.1)])
    high = advance(tracker, .5, lambda t: [detection(200)])
    low = advance(tracker, .5, lambda t: [detection(202, score=.1), detection(800, score=.1)])
    assert {t.track_id for t in high} == {t.track_id for t in low} == {1}
    assert tracker.ids_created == 1


def test_birth_threshold_below_high_score_threshold():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(birth=.2))
    output = advance(tracker, .5, lambda t: [detection(200, score=.3)])
    assert {t.track_id for t in output} == {1}


@pytest.mark.parametrize("fps", FPS)
def test_tentative_confirmation_and_optional_backfill(fps):
    tracker = SkyTracker(fps, 1000, 600, TrackerConfig(backfill=True))
    assert step(tracker, [detection(200)]) == []
    output = advance(tracker, .5, lambda t: [detection(200)])
    assert [t.frame for t in output] == list(range(1, tracker.frame + 1))
    assert {t.track_id for t in output} == {1}
    assert step(tracker, []) == []


def test_unconfirmed_tentative_is_never_emitted():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(backfill=True))
    assert not step(tracker, [detection(200)])
    assert not advance(tracker, .5, lambda t: [])
    assert tracker.ids_created == 0
    assert not tracker.tracks


def test_backfill_cannot_reuse_id_observed_during_candidate_lifetime():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(backfill=True, confirm_s=.4, confirm_window_s=.6))
    output = advance(tracker, .7, lambda t: [detection(200)])
    # The candidate coexists with ID 1 before ID 1 becomes LOST.
    output += advance(tracker, .1, lambda t: [detection(200), detection(240)])
    output += advance(tracker, .6, lambda t: [detection(240)])
    keys = [(t.frame, t.track_id) for t in output]
    assert len(keys) == len(set(keys))
    assert tracker.ids_created == 2
    assert tracker.reentries == 0


def test_lost_expiry_never_recycles_id_number():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(lost_expire_s=.5))
    first = advance(tracker, .5, lambda t: [detection(200)])
    advance(tracker, 1, lambda t: [])
    assert not tracker.tracks
    new = advance(tracker, .5, lambda t: [detection(200)])
    assert first[-1].track_id != new[-1].track_id
    assert tracker.ids_created == 2


def test_reentry_hook_can_veto_and_receives_context():
    seen = []

    class Veto:
        def cost(self, lost, candidate, ctx):
            seen.append(ctx)
            assert lost.status == "lost" and candidate.status == "tentative"
            assert lost.track_id not in ctx.active_ids
            assert candidate.history[-1]["crop"] is None
            assert candidate.history[-1]["feature"] is None
            return np.inf

    tracker = SkyTracker(30, 1000, 600, reentry_terms=[Veto()])
    advance(tracker, .5, lambda t: [detection(200)])
    advance(tracker, 1, lambda t: [])
    new = advance(tracker, .5, lambda t: [detection(200)])
    assert seen and seen[0].fps == 30 and seen[0].img_w == 1000
    assert {t.track_id for t in new} == {2}
    assert tracker.reentries == 0


@pytest.mark.parametrize("legacy_constructor", [False, True])
def test_reentry_term_lifecycle_order_and_public_state(legacy_constructor):
    events = []

    class RecordingTerm(ReentryTerm):
        def on_frame(self, t_s, T_img2sky, blind, dets, img_w, img_h):
            events.append(("frame", t_s))
            assert T_img2sky.shape == (2, 3)
            assert dets.ndim == 2 and dets.shape[1] == 5
            assert (img_w, img_h) == (1000, 600)

        def on_lost(self, track_id, cx_sky, cy_sky, vx_sky, vy_sky, w, h, t_s):
            events.append(("lost", track_id, t_s))
            assert np.isfinite([cx_sky, cy_sky, vx_sky, vy_sky]).all()
            assert w == h == pytest.approx(20)
            # Motion is 60 sky px/second, not 2 pixels/frame.
            if sum(e[0] == "lost" for e in events) == 1:
                assert vx_sky == pytest.approx(60, abs=10)

        def cost(self, lost_track, candidate, ctx):
            assert any(e == ("frame", ctx.t_s) for e in events)
            assert any(e[:2] == ("lost", lost_track.id) for e in events)
            assert lost_track.id == 1
            assert candidate.cx == pytest.approx(candidate.x[0])
            assert candidate.cy == pytest.approx(200)
            assert candidate.w == candidate.h == pytest.approx(20)
            assert candidate.score == .9
            assert ctx.pd_map is None
            events.append(("cost", ctx.t_s))
            return super().cost(lost_track, candidate, ctx)

        def on_drop(self, track_id, reason):
            assert reason in {"reacquired", "expired"}
            events.append(("drop", track_id, reason))

    term = RecordingTerm()
    cfg = TrackerConfig(lost_expire_s=.9, reentry_terms=[] if legacy_constructor else [term])
    tracker = SkyTracker(30, 1000, 600, cfg, **({"reentry_terms": [term]} if legacy_constructor else {}))
    advance(tracker, .8, lambda t: [detection(200 + 60 * t)])
    advance(tracker, .3, lambda t: [])
    assert not any(e[0] == "drop" for e in events)
    returned = advance(tracker, .3, lambda t: [detection(250)])
    assert {t.track_id for t in returned} == {1}
    assert events.index(("drop", 1, "reacquired")) > next(i for i, e in enumerate(events) if e[0] == "cost")
    advance(tracker, 1, lambda t: [])
    assert [e for e in events if e[0] == "drop"] == [("drop", 1, "reacquired"), ("drop", 1, "expired")]
    assert len([e for e in events if e[0] == "lost"]) == 2
    assert len([e for e in events if e[0] == "frame"]) == tracker.frame
    assert not tracker.tracks


def test_reentry_base_class_is_optional_noop_evidence():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(reentry_terms=[ReentryTerm()]))
    advance(tracker, .5, lambda t: [detection(200)])
    advance(tracker, .5, lambda t: [])
    returned = advance(tracker, .5, lambda t: [detection(200)])
    assert {t.track_id for t in returned} == {1}


def test_term_lifecycle_when_one_step_crosses_loss_and_expiry():
    events = []

    class Term(ReentryTerm):
        def on_lost(self, track_id, *args):
            events.append(("lost", track_id))

        def on_drop(self, track_id, reason):
            events.append((reason, track_id))

    cfg = TrackerConfig(confirm_s=0, lost_expire_s=.9, reentry_terms=[Term()])
    tracker = SkyTracker(.5, 1000, 600, cfg)
    assert step(tracker, [detection(200)])
    assert not step(tracker, [])
    assert events == [("lost", 1), ("expired", 1)]


def test_lost_extrapolation_uses_the_same_physical_speed_bound_as_reentry():
    tracker = SkyTracker(30, 1000, 600)
    advance(tracker, .5, lambda t: [detection(200)])
    track = tracker.tracks[0]
    # Simulate an unreliable final velocity (e.g. a camera-transform jump).
    track.status = "lost"
    track.x[2:] = [10000, 0]
    track.last_velocity = track.x[2:].copy()
    origin = track.x[:2].copy()
    advance(tracker, .5, lambda t: [])
    limit = tracker.cfg.max_speed_boxes_s * max(track.size)
    assert np.linalg.norm(track.x[:2] - origin) <= limit * .5
    returned = advance(tracker, .3, lambda t: [detection(200)])
    assert {t.track_id for t in returned} == {1}


@pytest.mark.parametrize("fps", FPS)
def test_overlapping_weak_duplicate_cannot_create_second_id(fps):
    tracker = SkyTracker(fps, 1000, 600)
    output = advance(tracker, 1, lambda t: [detection(200), detection(201, size=25, score=.3)])
    assert {t.track_id for t in output} == {1}
    assert tracker.ids_created == 1


@pytest.mark.parametrize("fps", FPS)
def test_one_confident_seed_then_only_weak_clutter_never_confirms(fps):
    tracker = SkyTracker(fps, 1000, 600)
    assert not step(tracker, [detection(200)])
    assert not advance(tracker, 1, lambda t: [detection(200, score=.1)])
    assert tracker.ids_created == 0


def test_all_new_confirmations_assigned_jointly():
    calls = []

    class JointEvidence:
        def cost(self, lost, candidate, ctx):
            calls.append((lost.track_id, candidate.last_position[1]))
            # Both prefer ID 1; candidate at y=220 has no valid ID 2.
            if candidate.last_position[1] > 210:
                return -1 if lost.track_id == 1 else np.inf
            return -2 if lost.track_id == 1 else -1

    tracker = SkyTracker(30, 1000, 600, reentry_terms=[JointEvidence()])
    first = advance(tracker, .5, lambda t: [detection(200, 200), detection(240, 200)])
    left_id = next(t.track_id for t in first if t.xyxy[0] == 190)
    advance(tracker, .7, lambda t: [])
    # Equidistant x so evidence, rather than position, chooses the global minimum.
    returned = advance(tracker, .4, lambda t: [detection(220, 200), detection(220, 220)])
    assert tracker.reentries == 2
    assert tracker.ids_created == 2
    assert len(calls) == 4
    assert {t.track_id for t in returned if t.xyxy[1] == 210} == {left_id}


def test_blind_frames_keep_uncertainty_finite_and_growing():
    tracker = SkyTracker(18.25, 1920, 1200)
    advance(tracker, .5, lambda t: [detection(400)])
    variance = tracker.tracks[0].P[0, 0]
    for _ in range(30):
        assert not step(tracker, [], blind=True)
    track = tracker.tracks[0]
    assert track.status == "lost"
    assert np.isfinite(track.P).all()
    assert track.P[0, 0] > variance


@pytest.mark.parametrize("kwargs", [{"fps": 0}, {"fps": np.nan}, {"img_w": 0}])
def test_invalid_tracker_metadata(kwargs):
    args = {"fps": 30, "img_w": 1000, "img_h": 600, **kwargs}
    with pytest.raises(ValueError):
        SkyTracker(**args)


@pytest.mark.parametrize("cfg", [{"lo": .7}, {"lost_expire_s": .1}, {"size_s": 0},
                                 {"confirm_s": 2}, {"reuse_margin": -1},
                                 {"detection_iou_gate": 0}, {"detection_iou_gate": np.nan}])
def test_invalid_configuration(cfg):
    with pytest.raises(ValueError):
        TrackerConfig(**cfg)


def evaluator():
    spec = importlib.util.spec_from_file_location("eval_idlayer", Path(__file__).resolve().parents[1] / "scripts/eval_idlayer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    frames = np.arange(1, 21)
    boxes = np.tile([-10., 190., 30., 210.], (len(frames), 1))
    np.savez(cache / "tiny.npz", frames=frames, boxes=boxes,
             scores=np.full(len(frames), .9), frame_index=frames,
             T=np.tile(IDENTITY, (len(frames), 1, 1)), blind=np.zeros(len(frames), bool),
             width=np.array(1000), height=np.array(600), n_frames=np.array(len(frames)),
             fps=np.array(30.), stab_ms=np.full(len(frames), .25))
    return cache


@pytest.mark.parametrize("no_gt", [True, False])
def test_cache_evaluator_smoke_and_sorted_backfill(tmp_path, no_gt):
    cache = synthetic_cache(tmp_path)
    root = tmp_path / "videos"
    seq = root / "tiny"
    seq.mkdir(parents=True)
    (seq / "video.mp4").touch()
    (seq / "gt.txt").write_text("".join(f"{f},1,0,190,30,20,1,1,1\n" for f in range(1, 21)))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"backfill": True}))
    out = tmp_path / "out"
    rows, overall = evaluator().run(SimpleNamespace(cache_dir=cache, videos=root, out=out, config=config, no_gt=no_gt,
                                                    camera_correction="on"))
    lines = [line.split(",") for line in (out / "tiny.txt").read_text().splitlines()]
    assert all(len(line) == 6 for line in lines)
    assert [int(line[0]) for line in lines] == list(range(1, 21))
    assert all(line[2:] == ["0.00", "190.00", "30.00", "20.00"] for line in lines)
    assert rows[0]["predicted_ids"] == 1
    assert rows[0]["frames_with_output"] == 20
    assert rows[0]["max_simultaneous_tracks"] == 1
    assert overall["stabilizer"]["mean_ms"] == .25
    assert (out / "results.json").is_file()
    if not no_gt:
        assert overall["metrics"]["idf1"] == 1
        assert overall["metrics"]["num_switches"] == 0


def test_cache_camera_correction_off_by_default_ignores_cached_transforms(tmp_path):
    cache = synthetic_cache(tmp_path) / "tiny.npz"
    with np.load(cache) as source:
        data = dict(source)
    # A still drone, but the cached camera transform jumps 3000 sky pixels at frame 11.
    data["T"] = np.tile(IDENTITY, (20, 1, 1))
    data["T"][10:, 0, 2] = 3000.0
    data["blind"][:] = True
    np.savez(cache, **data)
    module = evaluator()
    off, _, stab_off = module.replay_cache(cache, tmp_path / "off.txt", TrackerConfig())
    on, _, stab_on = module.replay_cache(cache, tmp_path / "on.txt", TrackerConfig(), camera_correction=True)
    assert off["predicted_ids"] == 1
    assert on["predicted_ids"] == 2
    assert max(stab_off) == 0 and min(stab_on) == .25


def test_cache_unsorted_and_empty_detection_frames(tmp_path):
    cache = synthetic_cache(tmp_path) / "tiny.npz"
    with np.load(cache) as source:
        data = dict(source)
    # Keep only every other detection, reversing their order in the file.
    order = np.arange(0, 20, 2)[::-1]
    for key in ("boxes", "scores", "frame_index"):
        data[key] = data[key][order]
    np.savez(cache, **data)
    row, _, _ = evaluator().replay_cache(cache, tmp_path / "pred.txt", TrackerConfig())
    assert row["frames"] == 20
    assert 0 < row["frames_with_output"] < 20
    assert row["predicted_ids"] == 1


def test_cache_contract_rejects_zero_based_frame_index(tmp_path):
    cache = synthetic_cache(tmp_path) / "tiny.npz"
    with np.load(cache) as source:
        data = dict(source)
    data["frame_index"] -= 1
    np.savez(cache, **data)
    with pytest.raises(ValueError, match="frame_index"):
        evaluator().load_cache(cache)


@pytest.mark.parametrize("overlap_frames", [5, 8])
def test_crossing_keeps_both_outputs_and_ids(overlap_frames):
    tracker = SkyTracker(30, 1000, 600)
    # Relative step 8 gives 5 overlaps; step 5 with a half-frame centre gives 8.
    speed, crossing = (4., 30.) if overlap_frames == 5 else (2.5, 30.5)
    before = None
    overlaps = 0
    for frame in range(1, 71):
        boxes = [detection(300 + speed * (frame - crossing), size=60, score=.95),
                 detection(300 - speed * (frame - crossing), size=60, score=.9)]
        # Use the review's 60 x 30 boxes.
        for box in boxes:
            box[1], box[3] = 185, 215
        output = step(tracker, boxes if frame % 2 else boxes[::-1])
        separation = abs(boxes[0][0] - boxes[1][0])
        if separation < 20:
            overlaps += 1
            assert len(output) == 2
        if frame == 20 or frame > 35:
            identities = tuple(next(t.track_id for t in output
                                    if np.allclose(t.xyxy, box[:4])) for box in boxes)
            if frame == 20:
                before = identities
            else:
                assert identities == before
    assert overlaps == overlap_frames
    assert tracker.ids_created == 2
    assert tracker.reentries == 0


def test_tentative_crossing_active_survives_with_all_backfill():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(backfill=True))
    second_frames = []
    for f in range(45):
        boxes = [detection(500 + 2 * (f - 20), size=30)]
        if f >= 16:
            boxes.append(detection(500 - 2 * (f - 20), size=30, score=.85))
        output = step(tracker, boxes)
        second_frames.extend(t.frame for t in output if t.track_id == 2)
    assert second_frames == list(range(17, 46))
    assert tracker.ids_created == 2
    assert tracker.reentries == 0


@pytest.mark.parametrize("score", [.3, .85, .9])
def test_duplicate_boxes_of_one_drone_still_make_one_track(score):
    tracker = SkyTracker(30, 1000, 600)
    output = advance(tracker, 1, lambda t: [detection(200), detection(201, score=score)])
    assert tracker.ids_created == 1
    assert {t.track_id for t in output} == {1}
    assert max(sum(t.frame == frame for t in output) for frame in range(1, 31)) == 1


@pytest.mark.parametrize("start", [1, 3, 6, 21, 37])
@pytest.mark.parametrize("status,threshold,frames,fps", [
    ("tentative", "tentative_miss_s", 9, 60),
    ("active", "active_miss_s", 6, 30),
    ("lost", "lost_expire_s", 600, 30),
])
def test_gap_boundary_independent_of_start_frame(start, status, threshold, frames, fps):
    cfg = TrackerConfig(confirm_s=0, **{threshold: frames / fps})
    tracker = SkyTracker(fps, 1000, 600, cfg)
    for _ in range(start - 1):
        step(tracker)
    step(tracker, [detection(200)])
    track = tracker.tracks[0]
    track.status = status
    for _ in range(frames):
        step(tracker)
    assert len(tracker.tracks) == 1
    assert track.status == status
    step(tracker)
    if status == "active":
        assert track.status == "lost"
    else:
        assert not tracker.tracks


@pytest.mark.parametrize("start", [1, 2, 3, 21, 37])
def test_confirm_window_boundary_independent_of_start_frame(start):
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(confirm_s=.3, confirm_window_s=.3))
    for _ in range(start - 1):
        step(tracker)
    step(tracker, [detection(200)])
    for _ in range(8):
        step(tracker, [detection(200, score=.2)])
    assert len(step(tracker, [detection(200)])) == 1
    assert tracker.ids_created == 1


def test_roll_45_degrees_preserves_elongated_box_reentry_id():
    tracker = SkyTracker(30, 1920, 1080)
    def box(centre):
        return [*(centre - [5, 20]), *(centre + [5, 20]), .9]
    first = advance(tracker, .5, lambda t: [box(np.array([500., 500.]))])
    advance(tracker, .5, lambda t: [])
    angle = np.pi / 4
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    T = np.column_stack((rotation, [0., 0.]))
    returned = []
    for _ in range(15):
        returned.extend(step(tracker, [box(rotation.T @ [500., 500.])], T))
    assert {t.track_id for t in first + returned} == {1}
    assert tracker.ids_created == 1
    assert tracker.reentries == 1
    np.testing.assert_allclose(tracker.tracks[0].size, [10, 40])


def test_active_miss_prediction_obeys_speed_limit():
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(confirm_s=0))
    step(tracker, [detection(200)])
    track = tracker.tracks[0]
    track.x[2:] = [10000., 0.]
    step(tracker)
    assert track.x[0] - 200 <= tracker.cfg.max_speed_boxes_s * 20 / 30 + 1e-9
    assert [t.track_id for t in step(tracker, [detection(200)])] == [1]
    assert tracker.ids_created == 1


def test_birth_measurement_counted_once_in_covariance():
    tracker = SkyTracker(30, 1000, 600)
    step(tracker, [detection(200)])
    track = tracker.tracks[0]
    np.testing.assert_allclose(track.P[:2, :2], np.eye(2) * tracker._noise(track.size))
    assert len(track.hits) == len(track.history) == 1


def test_duplicate_cannot_take_nearby_missed_drone_reservation():
    tracker = SkyTracker(30, 1000, 600)
    for _ in range(20):
        output = step(tracker, [detection(200, size=60), detection(225, size=60)])
    first_id = next(t.track_id for t in output if t.xyxy[0] == 170)
    output = step(tracker, [detection(200, size=60), detection(201, size=60, score=.85)])
    assert [t.track_id for t in output] == [first_id]
    assert tracker.ids_created == 2


# --- Image-edge evidence for returns (edge_margin_px / edge_same_bonus / edge_same_size_gate) ---

def edge_state(centre, size, last_seen, exit_edges=frozenset(), entry_edges=frozenset(), created=0.):
    from primesol.skytrack import TrackState
    centre, size = np.asarray(centre, float), np.asarray(size, float)
    return TrackState(x=np.r_[centre, 0., 0.], P=np.diag([25., 25., 100., 100.]), size=size.copy(),
                      created=created, last_seen=last_seen, last_position=centre.copy(),
                      last_velocity=np.zeros(2), exit_edges=frozenset(exit_edges),
                      entry_edges=frozenset(entry_edges), status="lost")


def edge_context(tracker, time_s):
    from primesol.skytrack import ReentryContext
    return ReentryContext(int(time_s * tracker.fps), time_s, tracker.fps, tracker.img_w, tracker.img_h,
                          IDENTITY.copy(), False, frozenset())


def test_edge_defaults_and_zero_margin_disables_edge_evidence():
    cfg = TrackerConfig()
    assert (cfg.edge_margin_px, cfg.edge_same_bonus, cfg.edge_same_size_gate) == (4.0, 1.0, 5.0)
    assert cfg.edge_mismatch_penalty == 0 and cfg.edge_full_size is False
    tracker = SkyTracker(30, 1000, 600, TrackerConfig(edge_margin_px=0))
    advance(tracker, .5, lambda t: [[985, 190, 1000, 210, .9]])
    advance(tracker, .5, lambda t: [])
    assert tracker.tracks[0].status == "lost" and tracker.tracks[0].exit_edges == frozenset()


def test_box_edges_use_the_margin_in_image_pixels():
    tracker = SkyTracker(30, 1000, 600)
    assert tracker._box_edges([0, 10, 20, 30]) == {"left"}
    assert tracker._box_edges([3.9, 10, 20, 30]) == {"left"}
    assert tracker._box_edges([5, 10, 20, 30]) == frozenset()
    assert tracker._box_edges([980, 580, 1000, 600]) == {"right", "bottom"}


def test_same_edge_bonus_prefers_the_drone_that_left_by_that_edge():
    tracker = SkyTracker(30, 1000, 600)
    ctx = edge_context(tracker, 2.0)
    candidate = edge_state([985, 230], [30, 30], 2.0, entry_edges={"right"}, created=1.9)
    by_edge = edge_state([960, 230], [30, 30], 1.0, exit_edges={"right"})
    mid_image = edge_state([960, 230], [30, 30], 1.0)
    assert tracker._reentry_cost(by_edge, candidate, ctx) == pytest.approx(
        tracker._reentry_cost(mid_image, candidate, ctx) - 1.0)
    other_edge = edge_state([960, 230], [30, 30], 1.0, exit_edges={"top"})
    assert tracker._reentry_cost(other_edge, candidate, ctx) == pytest.approx(
        tracker._reentry_cost(mid_image, candidate, ctx))  # mismatch penalty is opt-in (0)
    off = SkyTracker(30, 1000, 600, TrackerConfig(edge_margin_px=0))
    assert off._reentry_cost(by_edge, candidate, ctx) == pytest.approx(off._reentry_cost(mid_image, candidate, ctx))


def test_same_edge_size_gate_only_widens_same_edge_returns():
    tracker = SkyTracker(30, 1000, 600)
    ctx = edge_context(tracker, 2.0)
    candidate = edge_state([990, 230], [15, 30], 2.0, entry_edges={"right"}, created=1.9)
    cut_exit = edge_state([980, 230], [15 * 4.2, 30], 1.0, exit_edges={"right"})
    assert np.isfinite(tracker._reentry_cost(cut_exit, candidate, ctx))
    mid_image = edge_state([980, 230], [15 * 4.2, 30], 1.0)
    assert tracker._reentry_cost(mid_image, candidate, ctx) == np.inf
    too_big = edge_state([980, 230], [15 * 5.5, 30], 1.0, exit_edges={"right"})
    assert tracker._reentry_cost(too_big, candidate, ctx) == np.inf
    with pytest.raises(ValueError):
        TrackerConfig(edge_same_size_gate=2.0)


def test_step_records_exit_and_entry_edges_and_reuses_id():
    tracker = SkyTracker(30, 1000, 600)
    clip = lambda x: [x - 15, 185, min(x + 15, 1000.), 215, .9]
    first = advance(tracker, 1, lambda t: [clip(900 + 100 * t)])
    advance(tracker, 1, lambda t: [])
    lost = next(t for t in tracker.tracks if t.status == "lost")
    assert lost.exit_edges == {"right"}
    returned = advance(tracker, .6, lambda t: [clip(995 - 100 * t)])
    assert {t.track_id for t in returned} == {first[-1].track_id}
    active = next(t for t in tracker.tracks if t.status == "active")
    assert "right" in active.entry_edges
