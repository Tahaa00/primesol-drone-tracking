"""Causal per-ID CNN trust gate unit, integration and causality tests."""
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / "scripts"),
    str(Path(__file__).resolve().parents[1] / "src"),
]

from eval_idlayer import IDENTITY
from eval_realtime import replay
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.trust_gate import TrustGate
from primesol.types import Track
from run_pipeline import main, run_pipeline
from test_pipeline import fixture_cache, fixture_video


class ScriptedFilter:
    """Deterministic fake BranchFilter recording every call and alignment option."""

    def __init__(self, scores_by_call):
        self._scores = list(scores_by_call)
        self.calls = []

    def score(self, frames, boxes, align="local", prev_shift=None, **kwargs):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.calls.append((len(frames), boxes.copy(), align, prev_shift))
        if self._scores:
            next_scores = self._scores.pop(0)
            if callable(next_scores):
                return np.asarray(next_scores(frames, boxes), dtype=np.float32)
            return np.asarray(next_scores, dtype=np.float32)
        return np.ones(len(boxes), dtype=np.float32)


def _gray_stack(val=100):
    g = np.full((64, 64), val, np.uint8)
    return [g, g, g]


def _track(tid, frame, box=(10.0, 10.0, 30.0, 30.0), conf=0.9):
    return Track(tid, frame, np.asarray(box, dtype=np.float64), conf)


def _live(*tids):
    return [SimpleNamespace(track_id=tid) for tid in tids]


def test_suppression_before_trust_and_never_released_later():
    # Scores: 0.91 (mean 0.91 < 0.96), 0.98 (mean 0.945 < 0.96), 1.00 (mean ~0.963 >= 0.96).
    bf = ScriptedFilter([[0.91], [0.98], [1.00]])
    gate = TrustGate(bf, threshold=0.96)
    stack = _gray_stack()

    out1 = gate.filter(stack, [_track(1, 1)], _live(1))
    out2 = gate.filter(stack, [_track(1, 2)], _live(1))
    out3 = gate.filter(stack, [_track(1, 3)], _live(1))

    assert out1 == []
    assert out2 == []
    assert [(t.frame, t.track_id) for t in out3] == [(3, 1)]
    assert all(call[2] == "global" and call[3] is None for call in bf.calls)
    assert all(call[0] == 3 for call in bf.calls)
    assert gate.suppressed == 2
    assert gate.calls == 3


def test_trusted_id_makes_no_further_cnn_calls():
    bf = ScriptedFilter([[0.99]])
    gate = TrustGate(bf, threshold=0.96)
    stack = _gray_stack()

    assert [t.frame for t in gate.filter(stack, [_track(7, 1)], _live(7))] == [1]
    assert len(bf.calls) == 1

    for frame in range(2, 6):
        out = gate.filter(stack, [_track(7, frame)], _live(7))
        assert [(t.frame, t.track_id) for t in out] == [(frame, 7)]
    assert len(bf.calls) == 1
    assert gate.calls == 1


def test_returning_id_stays_trusted_without_cnn_calls():
    bf = ScriptedFilter([[0.99]])
    gate = TrustGate(bf, threshold=0.96)
    stack = _gray_stack()

    assert len(gate.filter(stack, [_track(2, 1)], _live(2))) == 1
    # Drone disappears (track_id 2 remains live as LOST in tracker.tracks).
    for _ in range(5):
        assert gate.filter(stack, [], _live(2)) == []
    # Drone returns keeping ID 2: emitted immediately with zero new CNN calls.
    out = gate.filter(stack, [_track(2, 7)], _live(2))
    assert [(t.frame, t.track_id) for t in out] == [(7, 2)]
    assert len(bf.calls) == 1


def test_state_dropped_for_dead_ids():
    # Track 1 gets 0.50 (< 0.96), then expires (no longer in live_tracks).
    # If ID 1 is later reused, its running mean must start fresh from 0.99, not (0.50 + 0.99) / 2 = 0.745.
    bf = ScriptedFilter([[0.50], [0.99]])
    gate = TrustGate(bf, threshold=0.96)
    stack = _gray_stack()

    assert gate.filter(stack, [_track(1, 1)], _live(1)) == []
    assert 1 in gate._state

    assert gate.filter(stack, [], _live()) == []
    assert 1 not in gate._state

    out = gate.filter(stack, [_track(1, 3)], _live(1))
    assert [(t.frame, t.track_id) for t in out] == [(3, 1)]
    assert len(bf.calls) == 2


def test_multiple_drones_batched_and_arbitrary_count():
    # Four simultaneous untrusted drones: two pass immediately, two remain suppressed.
    bf = ScriptedFilter([[0.99, 0.50, 0.97, 0.40], [0.60, 0.99]])
    gate = TrustGate(bf, threshold=0.96)
    stack = _gray_stack()

    tracks = [_track(i, 1, (10.0 * i, 10.0, 10.0 * i + 15.0, 25.0)) for i in range(1, 5)]
    out1 = gate.filter(stack, tracks, _live(1, 2, 3, 4))
    assert [t.track_id for t in out1] == [1, 3]
    assert len(bf.calls) == 1 and len(bf.calls[0][1]) == 4

    # Next frame: IDs 1 and 3 are trusted (not scored); only IDs 2 and 4 are scored.
    tracks2 = [_track(i, 2, (10.0 * i, 10.0, 10.0 * i + 15.0, 25.0)) for i in range(1, 5)]
    out2 = gate.filter(stack, tracks2, _live(1, 2, 3, 4))
    assert [t.track_id for t in out2] == [1, 3]
    assert len(bf.calls) == 2 and len(bf.calls[1][1]) == 2


def test_invalid_trust_gate_params():
    bf = ScriptedFilter([])
    for bad in (-0.1, 1.1, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            TrustGate(bf, bad)
    with pytest.raises(ValueError):
        TrustGate(None, 0.96)
    with pytest.raises(ValueError):
        TrustGate(bf, 0.96, align="invalid")
    gate = TrustGate(bf, 0.96)
    with pytest.raises(ValueError):
        gate.filter(_gray_stack(), [_track(None, 1)], _live())


def test_causality_prefix_replay_identical_rows(tmp_path):
    # Video with one moving drone (bright patch) and one static clutter burst (dark patch).
    n = 30
    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 120))
    assert writer.isOpened()
    boxes, scores, indices = [], [], []
    for i in range(1, n + 1):
        img = np.full((120, 160, 3), 80, np.uint8)
        x = int(20 + 2 * i)
        img[40:60, x:x + 20] = 220
        writer.write(img)
        if i < 12 or i > 18:
            boxes.append([float(x), 40.0, float(x + 20), 60.0])
            scores.append(0.9)
            indices.append(i)
        if 4 <= i <= 10:
            boxes.append([120.0, 80.0, 140.0, 100.0])
            scores.append(0.9)
            indices.append(i)
    writer.release()

    data = dict(
        frames=np.arange(1, n + 1),
        boxes=np.array(boxes),
        scores=np.array(scores),
        frame_index=np.array(indices),
        fps=np.array(20.0),
        width=np.array(160),
        height=np.array(120),
    )

    class IntensityFilter:
        def __init__(self):
            self.calls = 0

        def score(self, frames, crop_boxes, align="local", prev_shift=None, **kwargs):
            assert align == "global" and prev_shift is None and len(frames) == 3
            self.calls += 1
            out = []
            cur = frames[-1]
            for x1, y1, x2, y2 in crop_boxes:
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                out.append(0.99 if cur[cy, cx] > 150 else 0.40)
            return np.asarray(out, dtype=np.float32)

    cfg = TrackerConfig(realtime=True, reentry_motion_bridge=True, active_velocity_evidence=True)
    gate = TrustGate(IntensityFilter(), 0.96)
    full = tmp_path / "full.txt"
    replay(data, full, cfg, video=video, trust_gate=gate)
    full_rows = [",".join(row.split(",")[:6]) for row in full.read_text().splitlines()]

    # Clutter ID 2 is suppressed, drone ID 1 returns at frame 19 keeping ID 1.
    assert any(r.split(",")[1] == "1" for r in full_rows)
    assert not any(r.split(",")[1] == "2" for r in full_rows)

    for k in (1, 2, 3, 5, 10, 11, 15, 19, 25):
        prefix = tmp_path / "prefix.txt"
        replay(data, prefix, cfg, limit=k, video=video, trust_gate=gate)
        got = [",".join(row.split(",")[:6]) for row in prefix.read_text().splitlines()]
        assert got == [r for r in full_rows if int(r.split(",")[0]) <= k]


def test_run_pipeline_trust_gate_independent_of_per_det_filter_and_timed(tmp_path):
    # Low-confidence (< 0.5) detections must pass straight to tracker when only trust gate is active.
    source = fixture_video(tmp_path, frames=10)
    cache = tmp_path / "low_conf.npz"
    n = 10
    np.savez(
        cache,
        frames=np.arange(1, n + 1),
        n_frames=np.array(n),
        boxes=np.tile([40.0, 40.0, 55.0, 55.0], (n, 1)),
        scores=np.full(n, 0.35),
        frame_index=np.arange(1, n + 1),
        T=np.tile(np.eye(3)[:2], (n, 1, 1)),
        blind=np.zeros(n, bool),
        width=np.array(160),
        height=np.array(120),
        fps=np.array(20.0),
        stab_ms=np.zeros(n),
    )

    class GateOnlyCNN:
        def __init__(self):
            self.calls = 0

        def score(self, frames, boxes, align="local", prev_shift=None, **kwargs):
            assert align == "global" and prev_shift is None
            self.calls += 1
            return np.full(len(boxes), 0.99, dtype=np.float32)

    # Without trust gate / with confirm_s=0.10, score 0.35 < birth 0.5 would not birth;
    # test with score 0.45 vs birth? Wait: SkyTracker requires score >= birth (0.5) to birth!
    # So use a strong birth followed by 0.35 maintenance detections (which per-det CNN would drop!).
    scores = np.full(n, 0.35)
    scores[:3] = 0.90
    np.savez(
        cache,
        frames=np.arange(1, n + 1),
        n_frames=np.array(n),
        boxes=np.tile([40.0, 40.0, 55.0, 55.0], (n, 1)),
        scores=scores,
        frame_index=np.arange(1, n + 1),
        T=np.tile(np.eye(3)[:2], (n, 1, 1)),
        blind=np.zeros(n, bool),
        width=np.array(160),
        height=np.array(120),
        fps=np.array(20.0),
        stab_ms=np.zeros(n),
    )

    cnn = GateOnlyCNN()
    out = tmp_path / "detection.txt"
    summary = run_pipeline(source, out, cache=cache, cnn=cnn, cnn_trust_gate=0.96, realtime="on")

    # Track births on frames 1..3 (active at frame 3), trusted at frame 3 with 1 CNN call,
    # then frames 4..10 (score 0.35 < 0.5) are NOT filtered out and need NO further CNN calls.
    assert cnn.calls == 1
    assert summary["cnn_enabled"] is True
    assert summary["cnn_rejected"] == 0
    assert summary["cnn_trust_gate"] == 0.96
    assert summary["cnn_trust_calls"] == 1
    assert summary["stage_ms"]["cnn"]["mean"] > 0.0
    rows = [line.split(",") for line in out.read_text().splitlines()]
    tracked_frames = [int(r[0]) for r in rows if r[1] != "-1"]
    assert tracked_frames == list(range(3, n + 1))


def test_cli_trust_gate_validation_and_onnx_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from primesol.cnn_model import DroneCNN

    source = fixture_video(tmp_path, frames=8)
    cache = fixture_cache(tmp_path, n=8)
    onnx_path = tmp_path / "tiny.onnx"
    torch.onnx.export(
        DroneCNN().eval(),
        torch.zeros(1, 3, 64, 64),
        str(onnx_path),
        opset_version=11,
        input_names=["patches"],
        output_names=["logit"],
        dynamo=False,
    )

    # Requires --realtime on
    with pytest.raises(SystemExit):
        main(["--source", str(source), "--cache", str(cache), "--cnn-model", str(onnx_path), "--cnn-trust-gate", "0.96"])
    # Requires --cnn-model
    with pytest.raises(SystemExit):
        main(["--source", str(source), "--cache", str(cache), "--realtime", "on", "--cnn-trust-gate", "0.96"])
    # Rejects out-of-range
    with pytest.raises(SystemExit):
        main(["--source", str(source), "--cache", str(cache), "--realtime", "on", "--cnn-model", str(onnx_path), "--cnn-trust-gate", "1.5"])

    # Valid run with no model_card.json required
    main(["--source", str(source), "--cache", str(cache), "--realtime", "on", "--cnn-model", str(onnx_path), "--cnn-trust-gate", "0.0"])
    assert (tmp_path / "detection.txt").is_file()
