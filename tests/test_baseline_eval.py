"""Model-free regression tests for baseline scoring and discovery."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences, timing_summary


def synthetic(tmp_path, mode="perfect"):
    gt, pred = tmp_path / "gt.txt", tmp_path / "pred.txt"
    truth, predictions = [], []
    for frame in range(1, 11):
        for identity, x in ((1, 10), (2, 100)):
            predicted = identity
            if frame > 5:
                if mode == "swap":
                    predicted = 3 - identity
                elif mode == "one" and identity == 1:
                    predicted = 3
            truth.append(f"{frame},{identity},{x},10,20,20,1,1,1")
            predictions.append(f"{frame},{predicted},{x},10,20,20")
    gt.write_text("\n".join(truth) + "\n")
    pred.write_text("\n".join(predictions) + "\n")
    return mot_accumulator(gt, pred)


def test_perfect_predictions(tmp_path):
    scores = score_sequences([synthetic(tmp_path)], ["perfect"])
    for row in scores.values():
        assert row["idf1"] == 1
        assert row["mota"] == 1
        assert row["num_switches"] == 0
        assert row["detection_f1"] == 1
        assert row["num_unique_objects"] == 2


@pytest.mark.parametrize("mode,switches", [("one", 1), ("swap", 2)])
def test_identity_switches(tmp_path, mode, switches):
    # motmetrics counts each object's identity change, so a full swap is two.
    row = score_sequences([synthetic(tmp_path, mode)], ["seq"])["seq"]
    assert row["num_switches"] == switches
    assert row["mota"] == pytest.approx(1 - switches / 20)


def test_overall_sums_events(tmp_path):
    perfect = synthetic(tmp_path)
    switched = synthetic(tmp_path, "one")
    row = score_sequences([perfect, switched], ["a", "b"])["OVERALL"]
    assert row["num_switches"] == 1
    assert row["num_unique_objects"] == 4
    assert row["mota"] == pytest.approx(39 / 40)


def test_discover_prefers_video_and_nested_gt(tmp_path):
    folder = tmp_path / "b"
    (folder / "gt").mkdir(parents=True)
    for name in ("video.mp4", "preview.mp4", "other.avi", "gt/gt.txt", "gt.txt"):
        (folder / name).touch()
    (tmp_path / "empty").mkdir()
    fallback = tmp_path / "a"
    fallback.mkdir()
    for name in ("preview_small.mp4", "clip.mov", "gt.txt"):
        (fallback / name).touch()
    assert discover_videos(tmp_path) == [
        ("a", fallback / "clip.mov", fallback / "gt.txt"),
        ("b", folder / "video.mp4", folder / "gt/gt.txt"),
    ]


@pytest.mark.parametrize("length,expected", [(5, 5), (10, 10), (12, 2)])
def test_warmup_timing(length, expected):
    result = timing_summary([0.1] * length)
    assert result["timed_frames"] == expected
    assert result["fps"] == pytest.approx(10)
    assert result["ms_per_frame"] == pytest.approx(100)


def test_empty_predictions(tmp_path):
    synthetic(tmp_path)
    (tmp_path / "pred.txt").write_text("")
    row = score_sequences([mot_accumulator(tmp_path / "gt.txt", tmp_path / "pred.txt")], ["seq"])["seq"]
    assert row["num_misses"] == 20
    assert row["idf1"] == 0


def test_stream_counts_empty_frames_and_uses_track_writer(tmp_path, monkeypatch):
    import numpy as np
    from types import ModuleType, SimpleNamespace
    from primesol.evaluation import evaluate_video

    fake_cv2 = ModuleType("cv2")
    fake_cv2.CAP_PROP_FRAME_WIDTH = 1
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 2
    fake_cv2.CAP_PROP_FPS = 3
    fake_cv2.CAP_PROP_FRAME_COUNT = 4
    wall_clock = [1_700_000_000.0]
    import primesol.evaluation as evaluation
    import time
    monkeypatch.setattr(evaluation, "time", SimpleNamespace(time=lambda: wall_clock[0], perf_counter=time.perf_counter))

    def capture(_):
        images = iter([np.full((80, 100, 3), f, dtype=np.uint8) for f in (1, 2, 3)])
        def read():
            image = next(images, None)
            wall_clock[0] += 1
            return image is not None, image
        return SimpleNamespace(isOpened=lambda: True, get=lambda prop: {1: 100, 2: 80, 3: 9, 4: 3}[prop],
                               read=read, release=lambda: None)

    fake_cv2.VideoCapture = capture
    fake_torch = ModuleType("torch")
    fake_ultralytics = ModuleType("ultralytics")
    calls, instances = [], []

    class Tensor:
        def __init__(self, values):
            self.values = np.array(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Model:
        def __init__(self, weights):
            instances.append(weights)

        def track(self, **kwargs):
            calls.append(kwargs)
            index = kwargs["source"][0, 0, 0]
            wall_clock[0] += .25
            if index == 1:
                return [SimpleNamespace(boxes=None)]
            if index == 2:
                return [SimpleNamespace(boxes=SimpleNamespace(id=None))]
            return [SimpleNamespace(boxes=SimpleNamespace(
                id=Tensor([7, 8]), xyxy=Tensor([[-1, -2, 101, 81], [110, 0, 120, 5]]), conf=Tensor([0.9, 0.8])))]


    fake_ultralytics.YOLO = Model
    for name, module in (("cv2", fake_cv2), ("torch", fake_torch), ("ultralytics", fake_ultralytics)):
        monkeypatch.setitem(sys.modules, name, module)
    args = SimpleNamespace(weights="weights.pt", tracker="tracker.yaml", imgsz=832, conf=0.1, save_video=False)
    for index in range(2):
        prediction = tmp_path / f"{index}.txt"
        row = evaluate_video(tmp_path / "video.mp4", prediction, args, "cpu")
        fields = [line.split(",") for line in prediction.read_text().splitlines()]
        assert [",".join(row[:6]) for row in fields] == [
            "1,-1,0,0,0,0", "2,-1,0,0,0,0", "3,7,0.00,0.00,100.00,80.00"]
        assert all(len(row) == 8 and float(row[7]) - float(row[6]) == .25 for row in fields)
        assert row["frames"] == 3
        assert row["predicted_ids"] == 1
        assert (row["width"], row["height"], row["source_fps"]) == (100, 80, 9)
    assert instances == ["weights.pt", "weights.pt"]
    assert len(calls) == 6 and all(call["persist"] for call in calls)


@pytest.mark.parametrize("columns", [6, 7, 8, 9])
def test_saved_prediction_columns_have_identical_metrics(tmp_path, columns):
    expected = score_sequences([synthetic(tmp_path)], ["seq"])
    pred = tmp_path / "pred.txt"
    suffix = {6: "", 7: ",0.8", 8: ",1763740800.412,1763740800.447", 9: ",0.8,1,1"}[columns]
    pred.write_text("\n".join(line + suffix for line in pred.read_text().splitlines()) + "\n")
    assert score_sequences([mot_accumulator(tmp_path / "gt.txt", pred)], ["seq"]) == expected


@pytest.mark.parametrize("missing", [False, True])
def test_score_only_all_misses_and_metadata(tmp_path, missing, monkeypatch):
    import json
    from types import SimpleNamespace
    import primesol.evaluation as evaluation

    synthetic(tmp_path)
    videos = tmp_path / "videos"
    seq = videos / "seq"
    seq.mkdir(parents=True)
    (seq / "video.mp4").touch()
    (seq / "gt.txt").write_text((tmp_path / "gt.txt").read_text())
    predictions = tmp_path / "saved"
    predictions.mkdir()
    if not missing:
        (predictions / "seq.txt").touch()
    monkeypatch.chdir(tmp_path)
    def no_inference(*args):
        pytest.fail("Score-only mode must not run inference")
    monkeypatch.setattr(evaluation, "evaluate_video", no_inference)
    tracker = Path(__file__).resolve().parents[1] / "configs/bytetrack_drone.yaml"
    args = SimpleNamespace(score_dir=str(predictions), weights=None, videos=str(videos),
                           out=None, tracker=str(tracker), imgsz=832, conf=0.1, iou=0.5,
                           device="cpu", save_video=False)
    rows, overall = evaluation.run_baseline(args)
    assert rows[0]["metrics"]["recall"] == 0
    assert overall["metrics"]["num_misses"] == 20
    assert overall["fps"] is None and overall["ms_per_frame"] is None
    report = json.loads((tmp_path / "runs/baseline/score_saved/results.json").read_text())
    assert report["metadata"]["score_dir"] == str(predictions)
    assert "weights" not in report["metadata"]
    assert report["metadata"]["tracker"] == str(tracker)
    assert report["metadata"]["tracker_type"] == "bytetrack"


@pytest.mark.parametrize("name", ["bytetrack", "botsort"])
def test_tracker_configs_load_in_ultralytics(name):
    from ultralytics.trackers import BOTSORT, BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML

    path = Path(__file__).resolve().parents[1] / f"configs/{name}_drone.yaml"
    config = IterableSimpleNamespace(**YAML.load(path))
    tracker = {"botsort": BOTSORT, "bytetrack": BYTETracker}[name](config, frame_rate=30)
    assert tracker.args.tracker_type == name


def test_timed_results_keep_empty_frames_out_of_scores(tmp_path):
    from types import SimpleNamespace
    from primesol.evaluation import load_mot, run_baseline
    from primesol.mot_io import replay_matches

    seq = tmp_path / "clips" / "sample"
    seq.mkdir(parents=True)
    (seq / "video.mp4").touch()
    (seq / "gt.txt").write_text("2,3,0,0,4,5,1,1,1\n")
    predictions = seq / "detection.txt"
    predictions.write_text("1,-1,0,0,0,0,100.001,100.2\n"
                           "2,3,0,0,4,5,101.001,101.2\n"
                           "3,-1,0,0,0,0,102.001,102.2\n")
    (seq.parent / "sample.txt").write_text("")  # The canonical file takes precedence.
    data = load_mot(predictions)
    assert list(data.index) == [(2, 3)]
    assert data.iloc[0]["Confidence"] == 1 and data.iloc[0]["TimeAnswer"] == 101.2
    assert replay_matches(predictions, b"2,3,0.00,0.00,4.00,5.00\n")
    assert not replay_matches(predictions, b"2,8,0,0,4,5\n")
    args = SimpleNamespace(score_dir=seq.parent, videos=seq.parent, out=tmp_path / "metrics",
                           tracker=Path(__file__).resolve().parents[1] / "configs/bytetrack_drone.yaml",
                           imgsz=832, conf=.1, iou=.5, save_video=False)
    rows, overall = run_baseline(args)
    assert rows[0]["frames"] == 3 and overall["predicted_ids"] == 1
    assert overall["metrics"]["num_false_positives"] == 0 and overall["metrics"]["idf1"] == 1
