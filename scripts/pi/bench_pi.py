#!/usr/bin/env python3
"""Pi 5/Hailo-8 benchmark; no torch or Ultralytics imports.

Examples:
  python3 scripts/pi/bench_pi.py --mode decode --video clip.mp4
  python3 scripts/pi/bench_pi.py --mode infer --hef drone.hef --frames 500
  python3 scripts/pi/bench_pi.py --mode full --hef drone.hef --video clip.mp4 \
      --decoder ffmpeg --decode-scale --json results.json

Warmup frames are excluded from measurements. Full mode still tracks/writes
warmup frames, preserving video frame indices. Full mode writes detection.txt
beside the video and reads through EOF unless --frames limits measured frames.
Async infer time is submit-to-callback, including queueing and transfers.
NMS conversion is charged to postproc; --sync includes conversion in infer.
RGB is sent to the HEF. Stock multi-class HEFs track all classes together.
With --decode-scale, resize/letterbox time is included in the decode stage.
"""
import argparse
from contextlib import ExitStack, closing
import json
from itertools import count
import multiprocessing as mp
import mmap
from dataclasses import dataclass
from pathlib import Path
import platform
import queue
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from primesol.simple_track import SimpleTracker
from primesol.result_format import open_result, result_path, write_result_frame

clock = time.perf_counter


def geometry(source, target):
    """Return actual rounded resize dimensions and symmetric letterbox offsets."""
    sw, sh = source
    tw, th = target
    if sw * th == sh * tw:
        return tw, th, 0, 0
    ratio = min(tw / sw, th / sh)
    rw, rh = max(1, round(sw * ratio)), max(1, round(sh * ratio))
    return rw, rh, (tw - rw) // 2, (th - rh) // 2


def prepare(frame, source, target, scaled, color, destination):
    """Resize/color-convert into a slot owned until tracking has finished."""
    if scaled:
        np.copyto(destination, frame)
    else:
        rw, rh, left, top = geometry(source, target)
        destination.fill(114)
        cv2.resize(frame, (rw, rh), dst=destination[top:top + rh, left:left + rw])
    if color == "bgr24":
        cv2.cvtColor(destination, cv2.COLOR_BGR2RGB, dst=destination)
    return destination


def parse_nms(output, source, target, threshold):
    """HailoRT 4.23 native NMS: [batch][class][detection, yxyx+score]."""
    if len(output) != 1:
        raise ValueError("Expected NMS batch size 1")
    arrays = [np.asarray(d, dtype=np.float32).reshape(-1, 5) for d in output[0]]
    det = np.concatenate(arrays) if arrays else np.empty((0, 5), dtype=np.float32)
    det = det[np.isfinite(det).all(axis=1) & (det[:, 4] >= threshold)]
    boxes = det[:, [1, 0, 3, 2]].copy()
    tw, th = target
    rw, rh, left, top = geometry(source, target)
    sw, sh = source
    boxes *= [tw, th, tw, th]
    boxes -= [left, top, left, top]
    boxes *= [sw / rw, sh / rh, sw / rw, sh / rh]
    boxes = np.clip(boxes, [0, 0, 0, 0], [sw, sh, sw, sh])
    return boxes[np.all(boxes[:, 2:] > boxes[:, :2], axis=1)]


class Hailo:
    """Own HailoRT handles and reusable inference buffers."""
    def __init__(self, path, sync=False, inflight=4):
        self.path, self.sync, self.inflight = path, sync, inflight
        self.stack = ExitStack()

    def __enter__(self):
        try:
            import hailo_platform as hp
        except ImportError as exc:
            raise RuntimeError("Install HailoRT 4.23's hailo_platform on the Pi") from exc
        try:
            hef = hp.HEF(self.path)
            inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("Require one NHWC image input and one Hailo NMS output")
            inp, out = inputs[0], outputs[0]
            if "HAILO_NMS_BY_CLASS" not in str(out.format.order):
                raise ValueError("HEF needs HAILO_NMS_BY_CLASS; raw YOLO heads are unsupported")
            h, w, c = inp.shape
            if c != 3 or "NHWC" not in str(inp.format.order):
                raise ValueError(f"Require NHWC three-channel input, got {inp.shape}, {inp.format.order}")
            self.target = (w, h)
            self.classes = out.nms_shape.number_of_classes
            self.input_name, self.output_name = inp.name, out.name
            if not self.sync:
                params = hp.VDevice.create_params()
                params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
                device = self.stack.enter_context(hp.VDevice(params))
                model = device.create_infer_model(self.path)
                model.set_batch_size(1)
                model.input().set_format_type(hp.FormatType.UINT8)
                model.output(out.name).set_format_type(hp.FormatType.FLOAT32)
                self.configured = self.stack.enter_context(model.configure())
                self.slots = []
                for _ in range(self.inflight):
                    data = np.empty(inp.shape, dtype=np.uint8)
                    outputs = {out.name: np.empty(model.output(out.name).shape, dtype=np.float32)}
                    binding = self.configured.create_bindings(output_buffers=outputs)
                    binding.input().set_buffer(data)
                    self.slots.append(Slot(data, binding))
                return self
            device = self.stack.enter_context(hp.VDevice())
            params = hp.ConfigureParams.create_from_hef(hef, interface=hp.HailoStreamInterface.PCIe)
            groups = device.configure(hef, params)
            if len(groups) != 1:
                raise ValueError("Only single network-group HEFs are supported")
            group = groups[0]
            ip = hp.InputVStreamParams.make(group, quantized=True, format_type=hp.FormatType.UINT8)
            op = hp.OutputVStreamParams.make(group, quantized=False, format_type=hp.FormatType.FLOAT32)
            self.pipeline = self.stack.enter_context(hp.InferVStreams(group, ip, op, tf_nms_format=False))
            self.stack.enter_context(group.activate(group.create_params()))
            self.slots = [Slot(np.empty(inp.shape, dtype=np.uint8))]
            return self
        except BaseException:
            self.stack.close()
            raise

    def infer(self, frame):
        return self.pipeline.infer({self.input_name: frame})[self.output_name]

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


class Video:
    def __init__(self, args, backend, target=None):
        self.args, self.backend, self.target = args, backend, target
        self.proc = self.cap = self.errors = None

    def __enter__(self):
        try:
            cap = cv2.VideoCapture(self.args.video)
            self.cap = cap
            self.source = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            if self.backend == "ffmpeg" and shutil.which("ffprobe"):
                probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json",
                    self.args.video], capture_output=True, text=True, check=True, timeout=30)
                stream = json.loads(probe.stdout)["streams"][0]
                self.source = (int(stream["width"]), int(stream["height"]))
                num, den = map(int, stream["avg_frame_rate"].split("/"))
                self.fps = num / den if den else 0
            elif not cap.isOpened():
                raise RuntimeError(f"Cannot probe {self.args.video}; ffmpeg backend can use ffprobe if installed")
            if min(self.source) <= 0:
                raise RuntimeError("Video dimensions unavailable")
            self.size = self.target if self.args.decode_scale else self.source
            if self.backend == "ffmpeg":
                cap.release()
                self.cap = None
                self.errors = tempfile.TemporaryFile()
                command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-noautorotate",
                           "-i", self.args.video, "-map", "0:v:0", "-an", "-sn", "-dn"]
                if self.args.decode_scale:
                    rw, rh, left, top = geometry(self.source, self.target)
                    tw, th = self.target
                    command += ["-vf", f"scale={rw}:{rh},pad={tw}:{th}:{left}:{top}:color=0x727272"]
                command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", self.args.pixel_format, "pipe:1"]
                self.proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.errors, bufsize=0)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def read(self, destination=None):
        if self.cap is not None:
            ok, frame = self.cap.read(destination) if destination is not None else self.cap.read()
            return frame if ok else None
        width, height = self.size
        count = width * height * 3
        data = destination if destination is not None else np.empty((height, width, 3), dtype=np.uint8)
        view, offset = memoryview(data).cast("B"), 0
        while offset < count:
            if not select.select([self.proc.stdout], [], [], TIMEOUT)[0]:
                raise TimeoutError("ffmpeg pipe did not deliver bytes within 10 seconds")
            n = self.proc.stdout.readinto(view[offset:])
            if not n:
                code = self.proc.wait(timeout=10)
                if code or offset:
                    self.errors.seek(0)
                    error = self.errors.read().decode(errors="replace")[-2000:]
                    raise RuntimeError(f"ffmpeg failed/truncated frame (exit {code}): {error}")
                return None
            offset += n
        return data

    def __exit__(self, *_):
        if self.cap is not None:
            self.cap.release()
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
            self.proc.stdout.close()
        if self.errors is not None:
            self.errors.close()


def summarize(name, timings, elapsed, latency, **metadata):
    n = len(latency)
    return dict(name=name, frames=n, elapsed_s=elapsed, fps=n / elapsed if elapsed else 0,
                latency_ms={k: float(v) for k, v in zip(("p50", "p95", "max"),
                    np.percentile(latency, [50, 95, 100]) if n else [0, 0, 0])},
                stage_mean_ms={k: float(np.mean(v)) if v else None for k, v in timings.items()},
                **metadata)


# Every wait at the Python/Hailo boundary has a deadline. Decoder workers are
# daemons as a last resort; process workers can also be terminated on a stuck read.
TIMEOUT = 10


@dataclass
class Slot:
    data: np.ndarray
    binding: object = None
    job: object = None


@dataclass
class Frame:
    index: int
    image: np.ndarray
    source: tuple
    decoded_at: float
    decode_ms: float
    decode_start: float
    time_got_frame: float | None = None  # Unix seconds for decoded video frames


def put_until(q, item, stop):
    while not stop.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            pass
    return False


def decode_worker(args, backend, target, messages, free, stop, started):
    """Only slot indices cross the process boundary; pixels stay in shared RAM."""
    memory = backing = None
    if mp.parent_process() is not None:
        # Process.terminate() must still unwind Video and stop its ffmpeg child.
        def terminate(_signal, _frame):
            raise SystemExit("Decoder terminated")
        signal.signal(signal.SIGTERM, terminate)
    try:
        with Video(args, backend, target) as video:
            w, h = video.size
            # File-backed shared memory works on both Linux and sandboxed macOS.
            backing = tempfile.NamedTemporaryFile(prefix="pi-bench-")
            backing.truncate(args.queue_size * w * h * 3)
            memory = mmap.mmap(backing.fileno(), 0)
            images = np.ndarray((args.queue_size, h, w, 3), np.uint8, buffer=memory)
            put_until(messages, ("info", (video.source, video.fps, video.size, backing.name)), stop)
            if not started.wait(TIMEOUT):
                raise TimeoutError("Decoder shared-memory handshake timed out")
            indices = count(1) if args.frames is None else range(1, args.warmup + args.frames + 1)
            for index in indices:
                while not stop.is_set():
                    try:
                        slot = free.get(timeout=0.1)
                        break
                    except queue.Empty:
                        pass
                else:
                    return
                before = clock()
                image = video.read(images[slot])
                got_frame = time.time()
                after = clock()
                if image is None:
                    break
                # OpenCV may return a different buffer for some video backends.
                if not np.shares_memory(image, images[slot]):
                    np.copyto(images[slot], image)
                if not put_until(messages, ("frame", (index, slot, after, (after-before)*1000, before, got_frame)), stop):
                    return
            put_until(messages, ("eof", None), stop)
    except BaseException as exc:
        put_until(messages, ("error", f"Decoder: {type(exc).__name__}: {exc}"), stop)
    finally:
        if memory is not None:
            memory.close()
        if backing is not None:
            backing.close()


class Frames:
    """Bounded decoder with identical timing/slot ownership in thread and process modes."""
    def __init__(self, args, backend, target):
        self.args, self.backend, self.target = args, backend, target
        self.memory = self.worker = None
        context = mp.get_context("spawn") if args.decode_proc else None
        self.messages = context.Queue(args.queue_size) if context else queue.Queue(args.queue_size)
        self.free = context.Queue(args.queue_size) if context else queue.Queue(args.queue_size)
        self.stop = context.Event() if context else threading.Event()
        self.started = context.Event() if context else threading.Event()
        self.context = context

    def receive(self):
        try:
            kind, value = self.messages.get(timeout=TIMEOUT)
        except queue.Empty as exc:
            raise TimeoutError("Decoder did not deliver a frame within 10 seconds") from exc
        if kind == "error":
            raise RuntimeError(value)
        return kind, value

    def __enter__(self):
        try:
            for index in range(self.args.queue_size):
                self.free.put(index)
            factory = self.context.Process if self.context else threading.Thread
            self.worker = factory(target=decode_worker, args=(self.args, self.backend, self.target,
                self.messages, self.free, self.stop, self.started), daemon=True)
            self.worker.start()
            kind, info = self.receive()
            if kind != "info":
                raise RuntimeError("Decoder metadata missing")
            self.source, self.fps, self.size, name = info
            with open(name, "r+b") as backing:
                self.memory = mmap.mmap(backing.fileno(), 0)
            w, h = self.size
            self.images = np.ndarray((self.args.queue_size, h, w, 3), np.uint8, buffer=self.memory)
            self.started.set()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __iter__(self):
        while True:
            kind, value = self.receive()
            if kind == "eof":
                return
            index, slot, after, ms, before, got_frame = value
            try:
                yield Frame(index, self.images[slot], self.source, after, ms, before, got_frame)
            finally:
                put_until(self.free, slot, self.stop)

    def __exit__(self, *_):
        self.stop.set()
        self.started.set()
        if self.worker is not None:
            self.worker.join(timeout=TIMEOUT)
            if self.worker.is_alive() and self.context:
                self.worker.terminate()
                self.worker.join(timeout=3)
            alive = self.worker.is_alive()
        else:
            alive = False
        if self.memory is not None:
            self.memory.close()
        if self.context:
            for q in (self.messages, self.free):
                q.cancel_join_thread()
                q.close()
        if alive:
            raise RuntimeError("Decoder failed to shut down within deadline")


def ordered_inference(hailo, frames, args):
    """Hold each slot until its ordered consumer finishes, including MOT writes.

    Callbacks only timestamp/enqueue; NMS conversion runs in the consumer. The
    pending dictionary is the reorder buffer and can never exceed the slot pool.
    """
    completed = queue.Queue(len(hailo.slots))
    pending, reordered = {}, {}
    available = list(hailo.slots)
    frames = iter(frames)
    eof = False
    try:
        while not eof or pending:
            while available and not eof:
                try:
                    frame = next(frames)
                except StopIteration:
                    eof = True
                    break
                slot = available.pop()
                before = clock()
                if args.mode == "infer":
                    np.copyto(slot.data, frame.image)
                else:
                    prepare(frame.image, frame.source, hailo.target, args.decode_scale,
                            args.pixel_format if args.decoder == "ffmpeg" else "bgr24", slot.data)
                resized = clock()
                pending[frame.index] = (slot, frame, (resized-before)*1000)
                if args.sync:
                    submitted = clock()
                    raw = hailo.infer(slot.data[None])
                    reordered[frame.index] = (clock()-submitted, raw)
                else:
                    hailo.configured.wait_for_async_ready(timeout_ms=TIMEOUT*1000, frames_count=1)
                    submitted = clock()

                    def callback(completion_info, index=frame.index, start=submitted):
                        completed.put_nowait((index, clock()-start, completion_info.exception))

                    slot.job = hailo.configured.run_async([slot.binding], callback=callback)
            if not pending:
                break
            index = next(iter(pending))
            while index not in reordered:
                try:
                    done, seconds, error = completed.get(timeout=TIMEOUT)
                except queue.Empty as exc:
                    raise TimeoutError("Hailo callback timed out after 10 seconds") from exc
                if error is not None:
                    raise RuntimeError(f"Hailo callback frame {done}: {error}")
                reordered[done] = (seconds, None)
            slot, frame, resize_ms = pending[index]
            seconds, raw = reordered.pop(index)
            # job.wait also fences callback completion before this slot is reused.
            if slot.job is not None:
                slot.job.wait(TIMEOUT*1000)
                slot.job = None
            yield frame, slot, raw, resize_ms, seconds*1000
            del pending[index]
            available.append(slot)
    finally:
        # Keep buffers alive through every outstanding job, including on failures.
        deadline = clock() + TIMEOUT
        errors = []
        for slot in hailo.slots:
            if slot.job is not None:
                try:
                    slot.job.wait(max(1, int((deadline-clock())*1000)))
                except Exception as exc:
                    errors.append(str(exc))
                slot.job = None
        if hasattr(frames, "close"):
            frames.close()
        if errors and sys.exc_info()[0] is None:
            raise RuntimeError("Hailo shutdown: " + "; ".join(errors))


def config(args, backend=None):
    return dict(inflight=args.inflight, sync=args.sync, decode_proc=args.decode_proc,
                decoder=backend or args.decoder, decode_scale=args.decode_scale)


def decode(args, backend, target):
    with Frames(args, backend, target) as video:
        samples, start, end = [], None, None
        for frame in video:
            if frame.index > args.warmup:
                if start is None:
                    start = frame.decode_start
                end = clock()
                samples.append(frame.decode_ms)
        return summarize(f"decode/{backend}", {"decode": samples},
                         end-start if start is not None else 0, samples,
                         source_wh=video.source, source_fps=video.fps, output_wh=video.size,
                         pixel_format=args.pixel_format if backend == "ffmpeg" else "bgr24",
                         **config(args, backend))


def infer(args):
    with Hailo(args.hef, args.sync, args.inflight) as hailo:
        w, h = hailo.target
        image = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)

        def inputs():
            for index in range(1, args.warmup+args.frames+1):
                now = clock()
                yield Frame(index, image, hailo.target, now, 0, now)

        samples, latency, start, end = [], [], None, None
        with closing(ordered_inference(hailo, inputs(), args)) as results:
            for frame, slot, raw, resize_ms, infer_ms in results:
                if frame.index > args.warmup:
                    if start is None:
                        start = frame.decode_start
                    end = clock()
                    samples.append(infer_ms)
                    latency.append((end-frame.decoded_at)*1000)
        return summarize("infer", {"infer": samples}, end-start if start is not None else 0, latency,
                         model_wh=hailo.target, classes=hailo.classes, **config(args),
                         latency_scope="generated input through ordered completion; infer stage is submit to callback (blocking call with --sync)")


def full(args):
    timings = {stage: [] for stage in ("decode", "resize", "infer", "postproc", "track")}
    latency, tracker = [], SimpleTracker(max_lost=90)
    start = end = None
    rows = 0
    out = result_path(args.video, args.out)
    with open_result(out) as output, Hailo(args.hef, args.sync, args.inflight) as hailo:
        with Frames(args, args.decoder, hailo.target) as video, closing(ordered_inference(hailo, video, args)) as results:
            for frame, slot, raw, resize_ms, infer_ms in results:
                before = clock()
                if not args.sync:
                    # get_buffer transforms native NMS into a per-class list (no batch axis).
                    raw = [slot.binding.output(hailo.output_name).get_buffer()]
                boxes = parse_nms(raw, frame.source, hailo.target, args.score)
                parsed = clock()
                tracks = tracker.update(boxes, frame=frame.index)
                answer = time.time()
                lines = (f"{frame.index},{ident},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f}"
                         for ident, (x1, y1, x2, y2) in tracks)
                write_result_frame(output, frame.index, lines, frame.time_got_frame, answer)
                output.flush()
                tracked = clock()
                rows += max(1, len(tracks))
                if frame.index > args.warmup:
                    if start is None:
                        start = frame.decode_start
                    end = tracked
                    latency.append((tracked-frame.decoded_at)*1000)
                    for key, value in zip(timings, (frame.decode_ms, resize_ms, infer_ms,
                                                   (parsed-before)*1000, (tracked-parsed)*1000)):
                        timings[key].append(value)
        if not rows:
            raise ValueError("Source contained no decoded frames")
        return summarize("full", timings, end-start if start is not None else 0, latency,
                         model_wh=hailo.target, classes=hailo.classes, mot_rows=rows,
                         queue_size=args.queue_size, source_wh=video.source, source_fps=video.fps,
                         **config(args), latency_scope="decode completed through MOT write, including queue waits; track includes write")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("decode", "infer", "full"), default="full")
    parser.add_argument("--hef")
    parser.add_argument("--video")
    parser.add_argument("--frames", type=int, help="Measured frames after warmup (default: full video; 300 in decode/infer mode)")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--out", help="Full-mode result path (default: detection.txt beside the source video)")
    parser.add_argument("--json", default="results.json")
    parser.add_argument("--decoder", choices=("auto", "opencv", "ffmpeg"), default="auto",
                        help="decode: auto compares both; full: auto uses ffmpeg when installed")
    parser.add_argument("--decode-scale", action=argparse.BooleanOptionalAction, default=None,
                        help="ffmpeg letterbox to HEF dimensions (default for full/ffmpeg); --no-decode-scale keeps native resolution")
    parser.add_argument("--inflight", type=int, default=4)
    parser.add_argument("--sync", action="store_true", help="use the original blocking InferVStreams API")
    parser.add_argument("--decode-proc", action="store_true", help="decode in a child process using shared frame slots")
    parser.add_argument("--pixel-format", choices=("bgr24", "rgb24"), default="rgb24")
    parser.add_argument("--queue-size", type=int, default=2)
    parser.add_argument("--score", type=float, default=0.25)
    args = parser.parse_args()
    if args.frames is None and args.mode != "full":
        args.frames = 300
    if (args.frames is not None and args.frames <= 0) or args.warmup < 0 or args.queue_size <= 0 or args.inflight <= 0 or not 0 <= args.score <= 1:
        parser.error("frames/queue-size/inflight must be positive, warmup nonnegative, score within [0,1]")
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if args.mode == "full" and args.decoder == "auto":
        args.decoder = "ffmpeg" if has_ffmpeg else "opencv"
    if args.decode_scale is None:
        args.decode_scale = args.mode == "full" and args.decoder == "ffmpeg"
    if args.mode != "infer" and not args.video:
        parser.error("--video is required for decode/full")
    if args.mode == "full":
        args.out = str(result_path(args.video, args.out))
        if Path(args.out).resolve() == Path(args.json).resolve():
            parser.error("--json and the result file must have different paths")
    if (args.mode != "decode" or args.decode_scale) and not args.hef:
        parser.error("--hef is required for infer/full or --decode-scale")
    if args.decode_scale and args.decoder == "opencv":
        parser.error("--decode-scale requires ffmpeg")
    if (args.decoder == "ffmpeg" or args.decode_scale) and not has_ffmpeg:
        parser.error("ffmpeg is not installed")
    report = dict(hardware=platform.machine(), platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, opencv=cv2.__version__, warmup=args.warmup,
                  requested_frames=args.frames, configuration=vars(args).copy(), runs=[], errors=[])
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        report["hardware"] = model_path.read_text().rstrip("\x00\n")
    try:
        if args.mode == "decode":
            target = None
            if args.decode_scale:
                import hailo_platform as hp
                h, w, _ = hp.HEF(args.hef).get_input_vstream_infos()[0].shape
                target = (w, h)
            backends = [args.decoder] if args.decoder != "auto" else ["opencv"] + (["ffmpeg"] if has_ffmpeg else [])
            for backend in backends:
                if args.decode_scale and backend == "opencv":
                    # Keep the native OpenCV baseline even when ffmpeg scaling is requested.
                    scaled = args.decode_scale
                    args.decode_scale = False
                    try:
                        report["runs"].append(decode(args, backend, target))
                    except Exception as exc:
                        report["errors"].append(f"{backend}: {exc}")
                    finally:
                        args.decode_scale = scaled
                else:
                    try:
                        report["runs"].append(decode(args, backend, target))
                    except Exception as exc:
                        report["errors"].append(f"{backend}: {exc}")
        elif args.mode == "infer":
            report["runs"].append(infer(args))
        else:
            report["runs"].append(full(args))
    except Exception as exc:
        report["errors"].append(str(exc))
    print(f"{'Run':18} {'Frames':>7} {'FPS':>9} {'p50 ms':>9} {'p95 ms':>9} {'max ms':>9}")
    for result in report["runs"]:
        lat = result["latency_ms"]
        print(f"{result['name']:18} {result['frames']:7d} {result['fps']:9.2f} "
              f"{lat['p50']:9.2f} {lat['p95']:9.2f} {lat['max']:9.2f}")
        print("  mean ms: " + ", ".join(f"{k}={v:.3f}" for k, v in result["stage_mean_ms"].items() if v is not None))
        if result["frames"] == 0:
            report["errors"].append(f"{result['name']}: no measured frames (video shorter than warmup?)")
    for error in report["errors"]:
        print(f"ERROR: {error}", file=sys.stderr)
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
