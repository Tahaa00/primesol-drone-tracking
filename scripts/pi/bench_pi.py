#!/usr/bin/env python3
"""Pi 5/Hailo-8 benchmark; no torch or Ultralytics imports.

Examples:
  python3 scripts/pi/bench_pi.py --mode decode --video clip.mp4
  python3 scripts/pi/bench_pi.py --mode infer --hef drone.hef --frames 500
  python3 scripts/pi/bench_pi.py --mode full --hef drone.hef --video clip.mp4 \
      --decoder ffmpeg --decode-scale --out mot.txt --json results.json

Warmup frames are excluded from measurements. Full mode still tracks/writes
warmup frames, preserving video frame indices. --frames counts measured frames.
InferVStreams latency includes host transfers and HailoRT NMS conversion; this
is an inference-only benchmark, not a hardware-cycle measurement.
RGB is sent to the HEF. Stock multi-class HEFs track all classes together.
With --decode-scale, resize/letterbox time is included in the decode stage.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from primesol.simple_track import SimpleTracker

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


def prepare(frame, source, target, scaled, color):
    if not scaled:
        rw, rh, left, top = geometry(source, target)
        resized = cv2.resize(frame, (rw, rh))
        if (rw, rh) != target:
            tw, th = target
            frame = np.full((th, tw, 3), 114, dtype=np.uint8)
            frame[top:top + rh, left:left + rw] = resized
        else:
            frame = resized
    if color == "bgr24":
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(frame[None], dtype=np.uint8)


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
    """Keep all HailoRT handles owned by the inference thread."""
    def __init__(self, path):
        self.path = path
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
                raise ValueError("Require one NHWC image input and one on-chip NMS output")
            inp, out = inputs[0], outputs[0]
            if "HAILO_NMS_BY_CLASS" not in str(out.format.order):
                raise ValueError("HEF needs on-chip HAILO_NMS_BY_CLASS; raw YOLO heads are unsupported")
            h, w, c = inp.shape
            if c != 3 or "NHWC" not in str(inp.format.order):
                raise ValueError(f"Require NHWC three-channel input, got {inp.shape}, {inp.format.order}")
            self.target = (w, h)
            self.classes = out.nms_shape.number_of_classes
            self.input_name, self.output_name = inp.name, out.name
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
                command += ["-vsync", "0", "-f", "rawvideo", "-pix_fmt", self.args.pixel_format, "pipe:1"]
                self.proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.errors)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            return frame if ok else None
        width, height = self.size
        count = width * height * 3
        data = bytearray(count)
        view, offset = memoryview(data), 0
        while offset < count:
            n = self.proc.stdout.readinto(view[offset:])
            if not n:
                code = self.proc.wait(timeout=10)
                if code or offset:
                    self.errors.seek(0)
                    error = self.errors.read().decode(errors="replace")[-2000:]
                    raise RuntimeError(f"ffmpeg failed/truncated frame (exit {code}): {error}")
                return None
            offset += n
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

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
                    self.proc.wait()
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


def decode(args, backend, target):
    with Video(args, backend, target) as video:
        samples, start, end = [], None, None
        for index in range(args.warmup + args.frames):
            before = clock()
            frame = video.read()
            after = clock()
            if frame is None:
                break
            if index >= args.warmup:
                if start is None:
                    start = before
                end = after
                samples.append((after - before) * 1000)
        return summarize(f"decode/{backend}", {"decode": samples},
                         end - start if start is not None else 0, samples,
                         source_wh=video.source, source_fps=video.fps,
                         decode_scale=args.decode_scale, output_wh=video.size,
                         pixel_format=args.pixel_format if backend == "ffmpeg" else "bgr24")


def infer(args):
    with Hailo(args.hef) as hailo:
        w, h = hailo.target
        frame = np.random.default_rng(0).integers(0, 256, (1, h, w, 3), dtype=np.uint8)
        samples, start, end = [], None, None
        for i in range(args.warmup + args.frames):
            before = clock()
            hailo.infer(frame)
            after = clock()
            if i >= args.warmup:
                if start is None:
                    start = before
                end = after
                samples.append((after - before) * 1000)
        return summarize("infer", {"infer": samples}, end - start, samples,
                         model_wh=hailo.target, classes=hailo.classes,
                         latency_scope="blocking InferVStreams, including host transfers and NMS conversion")


def full(args):
    decoded, inferred = queue.Queue(args.queue_size), queue.Queue(args.queue_size)
    failures, ready = queue.Queue(), queue.Queue()
    stop = threading.Event()
    timings = {stage: [] for stage in ("decode", "resize", "infer", "postproc", "track")}
    latency, tracker = [], SimpleTracker(max_lost=90)

    def send(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def receive(q):
        while True:
            if not failures.empty():
                raise failures.get()
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                if stop.is_set():
                    raise RuntimeError("Pipeline stopped")

    def guarded(fn):
        try:
            fn()
        except BaseException as exc:
            failures.put(exc)
            stop.set()

    def inference_worker():
        with Hailo(args.hef) as hailo:
            send(ready, (hailo.target, hailo.classes))
            while not stop.is_set():
                item = receive(decoded)
                if item is None:
                    send(inferred, None)
                    return
                index, frame, source, decoded_at, decode_ms, decode_start = item
                before = clock()
                data = prepare(frame, source, hailo.target, args.decode_scale,
                               args.pixel_format if args.decoder == "ffmpeg" else "bgr24")
                resized_at = clock()
                output = hailo.infer(data)
                inferred_at = clock()
                send(inferred, (index, output, source, decoded_at, decode_start,
                                decode_ms, (resized_at - before) * 1000,
                                (inferred_at - resized_at) * 1000))

    def decode_worker():
        with Video(args, args.decoder, target) as video:
            info.update(source_wh=video.source, source_fps=video.fps)
            for index in range(1, args.warmup + args.frames + 1):
                if stop.is_set():
                    return
                before = clock()
                frame = video.read()
                after = clock()
                if frame is None:
                    break
                send(decoded, (index, frame, video.source, after, (after - before) * 1000, before))
            send(decoded, None)

    threads, info = [], {}
    start = end = None
    rows = 0
    try:
        worker = threading.Thread(target=lambda: guarded(inference_worker), daemon=True)
        worker.start()
        threads.append(worker)
        target, classes = receive(ready)
        with open(args.out, "w", buffering=1) as output:
            worker = threading.Thread(target=lambda: guarded(decode_worker), daemon=True)
            worker.start()
            threads.append(worker)
            while True:
                item = receive(inferred)
                if item is None:
                    break
                index, raw, source, decoded_at, decode_start, decode_ms, resize_ms, infer_ms = item
                before = clock()
                boxes = parse_nms(raw, source, target, args.score)
                parsed_at = clock()
                tracks = tracker.update(boxes, frame=index)
                for ident, box in tracks:
                    x1, y1, x2, y2 = box
                    output.write(f"{index},{ident},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f}\n")
                tracked_at = clock()
                rows += len(tracks)
                if index > args.warmup:
                    if start is None:
                        start = decode_start
                    end = tracked_at
                    latency.append((tracked_at - decoded_at) * 1000)
                    for key, value in zip(timings, (decode_ms, resize_ms, infer_ms,
                                                   (parsed_at - before) * 1000,
                                                   (tracked_at - parsed_at) * 1000)):
                        timings[key].append(value)
    finally:
        stop.set()
        for worker in threads:
            worker.join(timeout=15)
        if any(worker.is_alive() for worker in threads):
            raise RuntimeError("Pipeline worker failed to shut down within 15 seconds")
    return summarize("full", timings, end - start if start is not None else 0, latency,
                     model_wh=target, classes=classes, mot_rows=rows, queue_size=args.queue_size,
                     decode_scale=args.decode_scale, decoder=args.decoder, **info,
                     latency_scope="decode completed through MOT write, including queue waits; track includes write")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("decode", "infer", "full"), default="full")
    parser.add_argument("--hef")
    parser.add_argument("--video")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--out", default="mot.txt")
    parser.add_argument("--json", default="results.json")
    parser.add_argument("--decoder", choices=("auto", "opencv", "ffmpeg"), default="auto",
                        help="decode: auto compares both; full: auto uses ffmpeg when installed")
    parser.add_argument("--decode-scale", action="store_true", help="ffmpeg resize/letterbox directly to HEF dimensions")
    parser.add_argument("--pixel-format", choices=("bgr24", "rgb24"), default="rgb24")
    parser.add_argument("--queue-size", type=int, default=2)
    parser.add_argument("--score", type=float, default=0.25)
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup < 0 or args.queue_size <= 0 or not 0 <= args.score <= 1:
        parser.error("frames/queue-size must be positive, warmup nonnegative, score within [0,1]")
    if args.mode != "infer" and not args.video:
        parser.error("--video is required for decode/full")
    if (args.mode != "decode" or args.decode_scale) and not args.hef:
        parser.error("--hef is required for infer/full or --decode-scale")
    if args.decode_scale and args.decoder == "opencv":
        parser.error("--decode-scale requires ffmpeg")
    has_ffmpeg = shutil.which("ffmpeg") is not None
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
            if args.decoder == "auto":
                args.decoder = "ffmpeg" if has_ffmpeg else "opencv"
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
