"""Synthetic identity checks requiring only pytest and NumPy."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.simple_track import SimpleTracker


def test_two_moving_boxes_keep_ids():
    tracker = SimpleTracker()
    for f in range(20):
        boxes = [[10 + f * 4, 20, 30 + f * 4, 40],
                 [210 - f * 4, 80, 230 - f * 4, 100]]
        # Detector order is not identity.
        order = [0, 1] if f % 2 == 0 else [1, 0]
        tracks = tracker.update(np.array(boxes)[order])
        assert [ident for ident, _ in tracks] == [j + 1 for j in order]


def test_reappears_after_30_missing_frames():
    tracker = SimpleTracker()
    for f in range(1, 6):
        tracks = tracker.update([[f * 3, 10, f * 3 + 20, 30]], frame=f)
    ident = tracks[0][0]
    for f in range(6, 36):
        assert tracker.update([], frame=f) == []
    assert tracker.update([[108, 10, 128, 30]], frame=36)[0][0] == ident


def test_expiration_and_frame_validation():
    tracker = SimpleTracker(max_lost=2)
    assert tracker.update([[0, 0, 10, 10]])[0][0] == 1
    for _ in range(3):
        tracker.update([])
    assert tracker.update([[0, 0, 10, 10]])[0][0] == 2
    with pytest.raises(ValueError, match="increase"):
        tracker.update([], frame=1)


# Benchmark checks run on the host without importing hailo_platform.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pi import bench_pi as bench
from types import SimpleNamespace
import threading
import time


def bench_args(tmp_path, **overrides):
    values = dict(mode="full", hef="fake.hef", frames=16, warmup=0, inflight=4,
                  sync=False, decode_proc=False, decoder="opencv", decode_scale=False,
                  pixel_format="rgb24", queue_size=2, score=0.25,
                  video=str(tmp_path / "tiny.avi"), out=str(tmp_path / "mot.txt"))
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeJob:
    def __init__(self):
        self.done = threading.Event()

    def wait(self, timeout):
        if not self.done.wait(timeout / 1000):
            raise TimeoutError("fake job timed out")


class FakeBinding:
    def __init__(self, data):
        self.data = data
        self.result = np.zeros((1, 5), np.float32)

    def output(self, name):
        return self

    def get_buffer(self):
        return [self.result]


class FakeHailo:
    """Reverse the first entire window, then complete subsequent jobs immediately."""
    instances = []
    callback_error = None
    missing_callback = False

    def __init__(self, path, sync=False, inflight=4):
        self.target, self.classes, self.output_name = (32, 32), 1, "nms"
        self.slots = []
        for _ in range(1 if sync else inflight):
            data = np.empty((32, 32, 3), np.uint8)
            self.slots.append(bench.Slot(data, FakeBinding(data)))
        self.configured = self
        self.first = []
        self.window = len(self.slots)
        self.submissions = 0
        self.completion_order = []
        self.active = set()
        self.max_active = 0
        type(self).instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        assert not self.active

    def wait_for_async_ready(self, timeout_ms, frames_count):
        assert timeout_ms > 0 and frames_count == 1

    def run_async(self, bindings, callback=None):
        assert isinstance(bindings, list) and len(bindings) == 1
        binding = bindings[0]
        assert id(binding) not in self.active
        self.active.add(id(binding))
        self.max_active = max(self.max_active, len(self.active))
        self.submissions += 1
        job = FakeJob()
        item = (self.submissions, binding, callback, job)
        if self.submissions <= self.window:
            self.first.append(item)
            if len(self.first) == self.window:
                for entry in reversed(self.first):
                    self.complete(entry)
        else:
            self.complete(item)
        return job

    def complete(self, item):
        index, binding, callback, job = item
        binding.completed_index = index
        binding.result[:] = [0.1, 0.1, 0.6, 0.6, 0.9]
        self.completion_order.append(index)
        self.active.remove(id(binding))
        if not self.missing_callback:
            # HailoRT passes this keyword, not a positional argument.
            callback(completion_info=SimpleNamespace(exception=self.callback_error))
        job.done.set()

    def infer(self, data):
        return [[np.array([[0.1, 0.1, 0.6, 0.6, 0.9]], np.float32)]]


@pytest.mark.parametrize("inflight", [1, 4, 8])
def test_async_reorders_and_reuses_owned_buffers(tmp_path, inflight):
    args = bench_args(tmp_path, inflight=inflight)
    device = FakeHailo("fake", inflight=inflight)
    image = np.zeros((32, 32, 3), np.uint8)
    frames = (bench.Frame(i, image, (32, 32), time.perf_counter(), 0,
                          time.perf_counter()) for i in range(1, 3*inflight+1))
    delivered, bindings = [], set()
    for frame, slot, raw, resize_ms, infer_ms in bench.ordered_inference(device, frames, args):
        delivered.append(frame.index)
        bindings.add(id(slot.binding))
        assert slot.binding.completed_index == frame.index
        assert slot.binding.get_buffer()[0][0, 4] == pytest.approx(0.9)
        assert raw is None and infer_ms >= 0 and resize_ms >= 0
    assert delivered == list(range(1, 3*inflight+1))
    assert device.completion_order[:inflight] == list(range(inflight, 0, -1))
    assert len(bindings) == inflight
    assert device.max_active == inflight


def synthetic_video(tmp_path):
    path = str(tmp_path / "tiny.avi")
    writer = bench.cv2.VideoWriter(path, bench.cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG encoder unavailable")
    for index in range(16):
        writer.write(np.full((48, 64, 3), index*10, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("inflight", [1, 8])
@pytest.mark.parametrize("backend", ["opencv", "ffmpeg"])
@pytest.mark.parametrize("decode_proc", [False, True])
def test_full_fake_device_video(tmp_path, monkeypatch, backend, decode_proc, inflight):
    if backend == "ffmpeg" and not bench.shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    video = synthetic_video(tmp_path)
    args = bench_args(tmp_path, video=video, decoder=backend, decode_proc=decode_proc, inflight=inflight,
                      decode_scale=backend == "ffmpeg", warmup=4, frames=30)
    monkeypatch.setattr(bench, "Hailo", FakeHailo)
    before = time.time()
    result = bench.full(args)
    after = time.time()
    assert result["frames"] == 12  # EOF drains a partly filled window.
    assert result["decode_proc"] == decode_proc
    assert result["decoder"] == backend and result["inflight"] == inflight
    assert result["sync"] is False
    assert all(v >= 0 for v in result["stage_mean_ms"].values())
    rows = [line.split(",") for line in Path(args.out).read_text().splitlines()]
    assert all(len(row) == 8 for row in rows)
    assert [int(row[0]) for row in rows] == list(range(1, 17))
    assert {row[1] for row in rows} == {"1"}
    assert all([float(value) for value in row[2:6]] == pytest.approx([6.4, 0, 32, 30.4]) for row in rows)
    assert all(before <= float(row[6]) <= float(row[7]) <= after for row in rows)


def test_full_default_file_records_worker_receipt_and_tracker_answer(tmp_path, monkeypatch):
    video = synthetic_video(tmp_path)
    args = bench_args(tmp_path, video=video, sync=True, out=None, frames=None, warmup=3)
    detections = np.array([[0.1, 0.1, 0.6, 0.6, 0.9],
                           [0.2, 0.6, 0.7, 0.8, 0.9]], np.float32)
    worker_receipts = (1_700_000_000 + i for i in range(100))
    answers = (1_700_000_100 + i for i in range(100))

    def wall_time():
        return next(answers) if threading.current_thread() is threading.main_thread() else next(worker_receipts)

    responses = iter([detections, [], *([detections] * 14)])
    monkeypatch.setattr(bench, "time", SimpleNamespace(time=wall_time))
    monkeypatch.setattr(FakeHailo, "infer", lambda self, data: [[next(responses)]])
    monkeypatch.setattr(bench, "Hailo", FakeHailo)
    result = bench.full(args)
    rows = [line.split(",") for line in (tmp_path / "detection.txt").read_text().splitlines()]
    assert result["mot_rows"] == len(rows) == 31
    assert result["frames"] == 13  # Warmup excluded from metrics, present in output.
    assert [row[1] for row in rows[:2]] == ["1", "2"]
    assert rows[2][:6] == ["2", "-1", "0", "0", "0", "0"]
    assert rows[-1][0] == "16"
    for row in rows:
        offset = int(row[0]) - 1
        assert [float(value) for value in row[6:]] == [1_700_000_000 + offset, 1_700_000_100 + offset]


def test_callback_error_is_reported_in_json(tmp_path, monkeypatch):
    import json
    args = bench_args(tmp_path, mode="infer")
    monkeypatch.setattr(bench, "Hailo", FakeHailo)
    monkeypatch.setattr(FakeHailo, "callback_error", RuntimeError("device fault"))
    destination = tmp_path / "error.json"
    monkeypatch.setattr(sys, "argv", ["bench_pi.py", "--mode", "infer", "--hef", "fake",
                                    "--json", str(destination), "--warmup", "0"])
    assert bench.main() == 1
    report = json.loads(destination.read_text())
    assert any("Hailo callback frame" in error and "device fault" in error for error in report["errors"])


def test_missing_callback_has_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "TIMEOUT", 0.05)
    monkeypatch.setattr(FakeHailo, "missing_callback", True)
    args = bench_args(tmp_path, mode="infer", inflight=1)
    image = np.zeros((32, 32, 3), np.uint8)
    frame = bench.Frame(1, image, (32, 32), time.perf_counter(), 0, time.perf_counter())
    with pytest.raises(TimeoutError, match="callback timed out"):
        list(bench.ordered_inference(FakeHailo("fake", inflight=1), [frame], args))


def test_sync_path_and_config(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "Hailo", FakeHailo)
    args = bench_args(tmp_path, sync=True, video=synthetic_video(tmp_path))
    result = bench.full(args)
    assert result["sync"] is True and result["frames"] == 16
    assert len(Path(args.out).read_text().splitlines()) == 16


@pytest.mark.parametrize("inflight", [1, 8])
def test_hailort_adapter_formats_and_pool(tmp_path, monkeypatch, inflight):
    """Exercise real Hailo adapter initialization against the 4.23 API contract."""
    from contextlib import nullcontext
    streams, allocations = [], []

    class Stream:
        def __init__(self, shape):
            self.shape, self.buffer = shape, None
            streams.append(self)

        def set_format_type(self, dtype):
            self.dtype = dtype

        def set_buffer(self, array):
            self.buffer = array

        def get_buffer(self):
            return self.buffer

    class Binding:
        def __init__(self, outputs):
            self.inp = Stream((32, 32, 3))
            self.out = Stream((1, 501))
            self.out.set_buffer(outputs["nms"])

        def input(self):
            return self.inp

        def output(self, name):
            assert name == "nms"
            return self.out

    class Configured:
        def create_bindings(self, output_buffers=None):
            binding = Binding(output_buffers)
            allocations.append(binding)
            return binding

        def wait_for_async_ready(self, timeout_ms, frames_count):
            assert frames_count == 1

        def run_async(self, bindings, callback=None):
            job = FakeJob()
            callback(completion_info=SimpleNamespace(exception=None))
            job.done.set()
            return job

    class Model:
        def __init__(self):
            self.inp, self.out = Stream((32, 32, 3)), Stream((1, 501))

        def input(self):
            return self.inp

        def output(self, name):
            assert name == "nms"
            return self.out

        def set_batch_size(self, size):
            assert size == 1

        def configure(self):
            assert self.inp.dtype == "UINT8" and self.out.dtype == "FLOAT32"
            return nullcontext(Configured())

    class Device:
        @staticmethod
        def create_params():
            return SimpleNamespace()

        def __init__(self, params):
            assert params.scheduling_algorithm == "ROUND_ROBIN"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def create_infer_model(self, path):
            return Model()

    inp = SimpleNamespace(shape=(32, 32, 3), name="input", format=SimpleNamespace(order="NHWC"))
    out = SimpleNamespace(name="nms", format=SimpleNamespace(order="HAILO_NMS_BY_CLASS"),
                          nms_shape=SimpleNamespace(number_of_classes=1))
    hef = SimpleNamespace(get_input_vstream_infos=lambda: [inp], get_output_vstream_infos=lambda: [out])
    hp = SimpleNamespace(HEF=lambda path: hef, VDevice=Device,
                         HailoSchedulingAlgorithm=SimpleNamespace(ROUND_ROBIN="ROUND_ROBIN"),
                         FormatType=SimpleNamespace(UINT8="UINT8", FLOAT32="FLOAT32"))
    monkeypatch.setitem(sys.modules, "hailo_platform", hp)
    args = bench_args(tmp_path, mode="infer", inflight=inflight, frames=20)
    result = bench.infer(args)
    assert result["frames"] == 20 and result["inflight"] == inflight
    assert len(allocations) == inflight
    assert len({id(binding.inp.buffer) for binding in allocations}) == inflight
    assert len({id(binding.out.buffer) for binding in allocations}) == inflight
    assert all(binding.out.buffer.dtype == np.float32 for binding in allocations)


def test_process_decoder_pixels_and_early_shutdown(tmp_path):
    args = bench_args(tmp_path, video=synthetic_video(tmp_path), decode_proc=True)
    with bench.Frames(args, "opencv", (32, 32)) as frames:
        with bench.closing(iter(frames)) as images:
            for expected in range(3):
                frame = next(images)
                assert frame.index == expected+1
                assert np.mean(frame.image) == pytest.approx(expected*10, abs=2)
        worker = frames.worker
    assert not worker.is_alive()


def test_process_decoder_error_json(tmp_path, monkeypatch):
    import json
    destination = tmp_path / "error.json"
    monkeypatch.setattr(sys, "argv", ["bench_pi.py", "--mode", "decode", "--decoder", "opencv",
        "--video", str(tmp_path / "missing.mp4"), "--decode-proc", "--json", str(destination)])
    assert bench.main() == 1
    assert "Cannot probe" in json.loads(destination.read_text())["errors"][0]


@pytest.mark.parametrize("flags,decoder,scaled", [([], "ffmpeg", True),
    (["--decoder", "opencv"], "opencv", False),
    (["--decoder", "ffmpeg", "--no-decode-scale"], "ffmpeg", False)])
def test_cli_decode_defaults_and_run_config(tmp_path, monkeypatch, flags, decoder, scaled):
    import json
    destination = tmp_path / "config.json"
    monkeypatch.setattr(bench.shutil, "which", lambda name: "/fake/ffmpeg")

    def fake_full(args):
        assert args.decoder == decoder and args.decode_scale == scaled
        assert args.frames is None and args.out == "detection.txt"
        return bench.summarize("full", {}, 1, [1], **bench.config(args))

    monkeypatch.setattr(bench, "full", fake_full)
    monkeypatch.setattr(sys, "argv", ["bench_pi.py", "--hef", "fake", "--video", "tiny.avi",
        "--json", str(destination), "--decode-proc", "--inflight", "8", *flags])
    assert bench.main() == 0
    run = json.loads(destination.read_text())["runs"][0]
    assert {key: run[key] for key in ("inflight", "sync", "decode_proc", "decoder", "decode_scale")} == dict(
        inflight=8, sync=False, decode_proc=True, decoder=decoder, decode_scale=scaled)
