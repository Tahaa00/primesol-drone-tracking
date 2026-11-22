#!/usr/bin/env python3
"""Video -> YOLO or Hailo -> optional CNN -> sky ID recovery -> Fara detection.txt.

The command writes detection.txt beside the input video. With --realtime on,
completed frames are visible immediately; a failed run leaves a partial prefix.
Cloud is experimental and disabled by default. --cache replays existing detections
and camera transforms offline; its timing is not inference speed.
"""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.branchfilter import FrameBuffer
from primesol.result_format import result_path, staged_path, write_result_frame
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.stabilize import CameraMotion
from primesol.trust_gate import TrustGate
from primesol.video_stream import VideoFrames
from eval_idlayer import load_cache


class DetectionDump:
    """Lossless ordered tracker inputs, using the shared NPZ replay contract."""

    def __init__(self):
        self.detections, self.transforms, self.blind, self.stab_ms = [], [], [], []

    def append(self, dets, transform, blind, stab_ms):
        # Native async buffers can be reused; own every frame before advancing.
        self.detections.append(np.array(dets, dtype=np.float64, copy=True))
        self.transforms.append(np.array(transform, dtype=np.float64, copy=True))
        self.blind.append(bool(blind))
        self.stab_ms.append(stab_ms)

    def save(self, path, width, height, fps):
        n = len(self.detections)
        with Path(path).open('wb') as handle:
            np.savez_compressed(
                handle, frames=np.arange(1, n + 1, dtype=np.int64),
                boxes=np.concatenate(self.detections)[:, :4],
                scores=np.concatenate(self.detections)[:, 4],
                frame_index=np.concatenate([np.full(len(d), i + 1, dtype=np.int64)
                                            for i, d in enumerate(self.detections)]),
                T=np.asarray(self.transforms), blind=np.asarray(self.blind, dtype=bool),
                stab_ms=np.asarray(self.stab_ms, dtype=np.float64),
                width=np.int64(width), height=np.int64(height),
                fps=np.float64(fps), n_frames=np.int64(n))


@dataclass
class FrameResult:
    started: float
    received: float
    boxes: list = field(default_factory=list)
    answered: float | None = None


class OrderedResults:
    """Timestamp a frame when its last pending decision resolves; write in video order."""

    def __init__(self, stream, width, height, realtime=False):
        self.stream, self.width, self.height = stream, width, height
        self.realtime = realtime
        self.frames = {}
        self.next_frame = 1
        self.pending = set()
        self.detections = self.rows = 0
        self.identities = set()
        self.frame_times = []
        self.answer_times_ms = []
        self.delayed_frames = 0

    def update(self, frame, packet, tracks, pending, answered):
        if self.realtime and (pending or any(t.frame != frame for t in tracks)):
            raise ValueError('Realtime output must contain only finalized current-frame observations')
        self.frames[frame] = FrameResult(packet.started, packet.time_got_frame)
        for track in tracks:
            line = track.to_mot(img_w=self.width, img_h=self.height)
            if line is not None:
                self.frames[track.frame].boxes.append((track.track_id, line))
                self.detections += 1
                self.identities.add(track.track_id)
        self.pending.add(frame)
        if self.realtime:
            # Include formatting in availability time; no EOF or earlier-frame wait.
            answered = time.time()
        self._finalize(self.pending - pending, answered, decision_frame=frame)
        self.pending = pending
        if self.realtime:
            self.stream.flush()

    def finish(self):
        # At EOF, no future observation can promote the remaining held boxes.
        self._finalize(self.pending, time.time(), decision_frame=None)

    def _finalize(self, completed, answered, decision_frame):
        for frame in completed:
            self.frames[frame].answered = answered
            if frame != decision_frame:
                self.delayed_frames += 1
        while self.next_frame in self.frames:
            result = self.frames[self.next_frame]
            if result.answered is None:
                break
            lines = [line for _, line in sorted(result.boxes)]
            write_result_frame(self.stream, self.next_frame, lines, result.received, result.answered)
            self.answer_times_ms.append((result.answered - result.received) * 1000)
            self.rows += max(1, len(lines))
            self.frame_times.append((time.perf_counter() - result.started) * 1000)
            del self.frames[self.next_frame]
            self.next_frame += 1


def latency_summary(samples):
    p50, p95 = np.percentile(samples, [50, 95])
    return {'mean': float(np.mean(samples)), 'p50': float(p50),
            'p95': float(p95), 'max': float(np.max(samples))}


def check_output_paths(source, cache, output, dump):
    """Protect input files and keep the optional Python replay archive separate."""
    used = {Path(path).resolve() for path in (source, cache) if path is not None}
    for dest in (output, dump):
        if dest is None:
            continue
        path = Path(dest).resolve()
        if path in used:
            raise ValueError(f'Each output must have a separate path: {dest}')
        if path.exists() and not path.is_file():
            raise ValueError(f'Output destination is not a file: {dest}')
        used.add(path)


def run_pipeline(source, output=None, *, model=None, cache=None, detector=None, cnn=None, cnn_threshold=None,
                 cnn_trust_gate=None, cnn_trust_window=None,
                 cloud_enabled=False, device='cpu', imgsz=832, max_frames=0, decoder='auto', camera_correction='off', dump_detections=None, motion_bridge='off', active_velocity_evidence='off', output_min_support_s=0.0, realtime='off', output_min_support_frames=0):
    source = Path(source)
    output = result_path(source, output)
    check_output_paths(source, cache, output, dump_detections)
    dump = DetectionDump() if dump_detections else None
    if sum(value is not None for value in (model, cache, detector)) != 1:
        raise ValueError('Provide exactly one YOLO model, Hailo detector or detection cache')
    if camera_correction not in ('on','off'):
        raise ValueError('camera-correction must be on or off')
    if motion_bridge not in ('on', 'off'):
        raise ValueError('motion-bridge must be on or off')
    if active_velocity_evidence not in ('on', 'off'):
        raise ValueError('active-velocity-evidence must be on or off')
    if realtime not in ('on', 'off'):
        raise ValueError('realtime must be on or off')
    if not np.isfinite(output_min_support_s) or output_min_support_s < 0:
        raise ValueError('output-min-support-s must be finite and nonnegative')
    if cnn_trust_gate is not None:
        if isinstance(cnn_trust_gate, bool) or not np.isfinite(cnn_trust_gate) or not 0 <= cnn_trust_gate <= 1:
            raise ValueError('cnn-trust-gate must be finite and in [0, 1]')
        if realtime != 'on':
            raise ValueError('cnn-trust-gate requires realtime on')
        if cnn is None:
            raise ValueError('cnn-trust-gate requires a CNN model')
    if cnn_trust_window is not None:
        if cnn_trust_gate is None:
            raise ValueError('cnn-trust-window requires cnn-trust-gate')
        if isinstance(cnn_trust_window, bool) or not isinstance(cnn_trust_window, (int, np.integer)) or int(cnn_trust_window) < 1:
            raise ValueError('cnn-trust-window must be an integer >= 1')
        cnn_trust_window = int(cnn_trust_window)
    if cnn is not None:
        if cnn_threshold is None and cnn_trust_gate is None:
            raise ValueError('CNN requires a valid frozen validation threshold')
        if cnn_threshold is not None and (isinstance(cnn_threshold, bool) or not np.isfinite(cnn_threshold) or not 0 <= cnn_threshold <= 1):
            raise ValueError('CNN requires a valid frozen validation threshold')
    if decoder not in ('auto','opencv','ffmpeg'):
        raise ValueError('Unsupported video decoder')
    # Preserve the established pixel/decode path. FFmpeg remains explicit:
    # its alternative color conversion can change later re-entry assignments.
    decoder = 'opencv' if decoder == 'auto' else decoder
    data = load_cache(Path(cache)) if cache else None
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError('Cannot open source video')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width, height = (int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    count_hint = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    expected_frames = round(count_hint) if np.isfinite(count_hint) and count_hint > 0 else None
    if not np.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
        cap.release()
        raise ValueError('Video must have valid dimensions and FPS')
    if data is not None and not np.allclose([fps, width, height], [data['fps'], data['width'], data['height']]):
        cap.release()
        raise ValueError('Video/cache FPS or dimensions differ')
    cfg = TrackerConfig(reentry_motion_bridge=motion_bridge == 'on',
                        active_velocity_evidence=active_velocity_evidence == 'on',
                        output_min_support_s=output_min_support_s,
                        realtime=realtime == 'on', output_min_support_frames=output_min_support_frames)
    cloud = None
    if cloud_enabled:
        from primesol.cloud_term import CloudReentryTerm
        cloud = CloudReentryTerm(fps, width, height)
        cfg.reentry_terms = [cloud]
    tracker = SkyTracker(fps, width, height, cfg)
    motion = CameraMotion(fps=fps) if camera_correction == 'on' else None
    buffer = FrameBuffer()
    trust_gate = TrustGate(cnn, cnn_trust_gate, window=cnn_trust_window) if cnn_trust_gate is not None else None
    cached = {}
    if data is not None:
        for index in np.unique(data['frame_index']):
            mask = data['frame_index'] == index
            cached[int(index)] = np.column_stack((data['boxes'][mask], data['scores'][mask]))
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_num, capped, rejected = 0, 0, 0
    stage_times = {key: [] for key in ('decode','detector','stabilize','cnn','track','write')}
    start = time.perf_counter()
    early_eof = None
    with ExitStack() as outputs, ExitStack() as resources:
        resources.callback(cap.release)
        # Strict mode exposes flushed rows in detection.txt during the run.
        # A failed strict run intentionally leaves its completed prefix visible.
        temporary = output if cfg.realtime else outputs.enter_context(staged_path(output))
        if dump is not None:
            dump_path = Path(dump_detections)
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            dump_temp = outputs.enter_context(staged_path(dump_path))
        frames = resources.enter_context(VideoFrames(cap, source, width, height, decoder, max_frames))
        packets = detector.stream(frames,threshold=cfg.lo) if detector is not None and hasattr(detector,'stream') else frames
        if hasattr(packets,'close'):
            resources.callback(packets.close)
        with temporary.open('w') as handle:
            results = OrderedResults(handle, width, height, realtime=cfg.realtime)
            for packet in packets:
                image = packet.image
                frame_num += 1
                stages = dict.fromkeys(stage_times, 0.0)
                stages['decode'] = (packet.decoded - packet.started) * 1000
                if image.shape[:2] != (height, width):
                    raise ValueError('Video dimensions changed during decoding')
                if data is None:
                    stage_start = time.perf_counter()
                    if detector is not None:
                        # Native adapter retains classes for diagnostics; the existing
                        # single-target SkyTracker consumes xyxy + confidence only.
                        detected = np.asarray(packet.detections if packet.detections is not None else detector.detect(image, threshold=cfg.lo))
                        if detected.ndim != 2 or detected.shape[1] != 6 or not np.isfinite(detected).all():
                            raise ValueError('Hailo detector must return finite Nx6 xyxy,score,class rows')
                        dets = detected[:, :5]
                    else:
                        result = model.predict(image, imgsz=imgsz, conf=cfg.lo, device=device, classes=[0], verbose=False)[0]
                        boxes = result.boxes
                        dets = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())) if boxes is not None else np.empty((0, 5))
                    stages['detector'] = packet.detector_ms if packet.detections is not None else (time.perf_counter() - stage_start) * 1000
                    stage_start = time.perf_counter()
                    if motion is not None:
                        transform, blind, _ = motion.update(image, det_boxes_xyxy=dets[:, :4])
                        stages['stabilize'] = (time.perf_counter() - stage_start) * 1000
                    else:
                        transform, blind = np.eye(3)[:2], False
                else:
                    if frame_num > len(data['frames']):
                        raise ValueError('Video is longer than detection cache')
                    dets = cached.get(frame_num, np.empty((0, 5)))
                    transform, blind = (data['T'][frame_num-1], bool(data['blind'][frame_num-1])) if camera_correction == 'on' else (np.eye(3)[:2],False)
                if cnn is not None:
                    stage_start = time.perf_counter()
                    buffer.push(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                    if cnn_threshold is not None:
                        needs = dets[:, 4] < .5
                        scores = cnn.score(buffer.stack(), dets[needs, :4], conf=dets[needs, 4], max_boxes=20)
                        keep = np.ones(len(dets), bool)
                        keep[needs] = scores >= cnn_threshold
                        capped += int(np.isnan(scores).sum())
                        rejected += int((~keep).sum())
                        dets = dets[keep]
                    stages['cnn'] = (time.perf_counter() - stage_start) * 1000
                stage_start = time.perf_counter()
                if dump is not None:
                    dump.append(dets, transform, blind, stages['stabilize'])
                tracks = tracker.step(dets, transform, blind)
                stages['track'] = (time.perf_counter() - stage_start) * 1000
                if trust_gate is not None:
                    stage_start = time.perf_counter()
                    tracks = trust_gate.filter(buffer.stack(), tracks, tracker.tracks)
                    stages['cnn'] += (time.perf_counter() - stage_start) * 1000
                answered = time.time()
                stage_start = time.perf_counter()
                results.update(frame_num, packet, tracks, tracker.pending_output_frames(), answered)
                stages['write'] = (time.perf_counter() - stage_start) * 1000
                for key, value in stages.items():
                    stage_times[key].append(value)
            results.finish()
        if not frame_num:
            raise ValueError('Source video contained no decoded frames')
        if expected_frames is not None and data is None:
            # OpenCV counts may be approximate (especially variable-rate media).
            # Catch substantial premature EOF without rejecting small header drift.
            expected = min(max_frames, expected_frames) if max_frames else expected_frames
            tolerance = max(2, int(np.ceil(expected * .01)))
            if frame_num + tolerance < expected:
                message = f'Video ended early: decoded {frame_num}, expected approximately {expected} frames'
                if Path(output).exists() and not cfg.realtime:
                    # Never replace an earlier, complete result with a shorter one.
                    raise ValueError(message)
                # First run on this video (the live test): a short or variable-rate file
                # must still leave detection.txt for every decoded frame.
                early_eof = message
                print(f'WARNING: {message}; writing detection.txt for the decoded frames', file=sys.stderr)
        if data is not None and not max_frames and frame_num != len(data['frames']):
            raise ValueError('Video ended before detection cache')
        if dump is not None:
            dump.save(dump_temp, width, height, fps)
    elapsed = time.perf_counter() - start
    summary = {'frames': frame_num, 'rows': results.detections, 'result_rows': results.rows,
               'predicted_ids': len(results.identities),
               'seconds': elapsed, 'processing_fps': frame_num / elapsed,
               'frame_latency_ms': latency_summary(results.frame_times),
               'detection_txt': {'path': str(output), 'frames': frame_num,
                                 'empty_frames': results.rows - results.detections,
                                 'delayed_frames': results.delayed_frames,
                                 'answer_latency_ms': latency_summary(results.answer_times_ms),
                                 'warning': early_eof},
               'stage_ms': {key: {'mean': float(np.mean(values)), 'p95': float(np.percentile(values,95))}
                            for key,values in stage_times.items()},
               'decoder': decoder, 'camera_correction': camera_correction,
               'latency_scope': 'frame read start through ordered MOT write; includes inference/consumer queues',
               'stage_timing': 'Async detector submit/completion latency overlaps decode and tracking; stages are not additive in async mode.',
               'mode': 'cached replay' if data is not None else 'detector inference',
               'includes': 'video decode, detection (in inference mode), stabilization when enabled (in inference mode), optional CNN/cloud, tracking and MOT write',
               'hardware': f'{platform.system()} {platform.machine()}', 'device': 'hailo' if detector is not None else device,
               'detector': detector.metadata() if detector is not None else {'backend': 'cache' if data is not None else 'ultralytics'},
               'cnn_enabled': cnn is not None, 'cnn_rejected': rejected, 'cnn_capped': capped,
               'cnn_trust_gate': cnn_trust_gate,
               'cnn_trust_window': cnn_trust_window,
               'cnn_trust_calls': trust_gate.calls if trust_gate is not None else 0,
               'cnn_trust_suppressed': trust_gate.suppressed if trust_gate is not None else 0,
               'active_velocity_evidence': active_velocity_evidence, 'output_min_support_s': output_min_support_s,
               'realtime': realtime, 'output_min_support_frames': output_min_support_frames,
               'motion_bridge': motion_bridge, 'cloud_enabled': cloud_enabled, 'source_fps': fps, 'source_frame_count_hint': expected_frames, 'reentries': tracker.reentries}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--source', required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--weights', help='Local YOLO checkpoint; never trained here')
    choice.add_argument('--hef', help='Pi Hailo HEF with RGB NHWC input and native by-class NMS')
    parser.add_argument('--hailo-inflight', type=int, default=None, help='Bounded ordered Hailo async requests, 1..16; default 4, or 2 with --realtime on (Pi: same 26 ms median latency as 1, twice the FPS)')
    parser.add_argument('--hef-score-calibration', help='Optional HEF-hash-bound detector score JSON; default off')
    parser.add_argument('--hailo-sync', action='store_true', help='Diagnostic serial Hailo inference')
    parser.add_argument('--decoder', choices=['auto','opencv','ffmpeg'], default='auto', help='auto preserves OpenCV decoding; FFmpeg is an explicit comparison option')
    parser.add_argument('--hailo-class', type=int, action='append', help='Optional HEF class index, repeatable; all classes by default')
    choice.add_argument('--cache', help='Offline detection/transform NPZ matching source exactly')
    parser.add_argument('--cnn-model', help='Opt-in validated temporal CNN ONNX')
    parser.add_argument('--cnn-card', help='Frozen Fara-val model card beside ONNX by default')
    parser.add_argument('--cnn-trust-gate', type=float, default=None, help='Realtime-only causal per-ID CNN trust threshold in [0,1]; requires --realtime on and --cnn-model; default off')
    parser.add_argument('--cnn-trust-window', type=int, default=None, help='Sliding window length (>= 1) for CNN trust gate mean; requires --cnn-trust-gate; default all-history')
    parser.add_argument('--cloud', action='store_true', help='Experimental cloud; worsened current practice IDF1')
    parser.add_argument('--camera-correction', choices=['on','off'], default='off', help='CameraMotion correction; off follows the shared default, on restores stabilization')
    parser.add_argument('--motion-bridge', choices=['on', 'off'], default='off', help='Experimental short-gap re-entry motion bridge; default off')
    parser.add_argument('--active-velocity-evidence', choices=['on', 'off'], default='off', help='Experimental measured active velocity evidence; default off')
    parser.add_argument('--output-min-support-s', type=float, default=0.0, help='Measured active-ID support seconds: buffer/release normally, suppress until confirmed with --realtime on; default 0')
    parser.add_argument('--realtime', choices=['on', 'off'], default='off', help='Finalize, append and flush each current frame; suppress unconfirmed observations; default off')
    parser.add_argument('--output-min-support-frames', type=int, default=0, help='Realtime-only measured active-ID support gate; both frame and seconds gates must pass')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=832)
    parser.add_argument('--max-frames', type=int, default=0, help='Explicit preview limit; zero means complete video')
    args = parser.parse_args(argv)
    if args.hailo_inflight is None:
        args.hailo_inflight = 2 if args.realtime == 'on' else 4
    if args.max_frames < 0 or args.imgsz <= 0 or not 1 <= args.hailo_inflight <= 16:
        parser.error('max-frames must be nonnegative, imgsz positive and hailo-inflight within [1,16]')
    try:
        runner, threshold = None, None
        if args.hef_score_calibration and not args.hef:
            raise ValueError('--hef-score-calibration requires --hef')
        if args.hailo_class is not None and not args.hef:
            raise ValueError('--hailo-class requires --hef')
        if args.cnn_card and not args.cnn_model:
            raise ValueError('--cnn-card requires --cnn-model')
        if args.cnn_trust_gate is not None:
            if args.realtime != 'on':
                raise ValueError('--cnn-trust-gate requires --realtime on')
            if not args.cnn_model:
                raise ValueError('--cnn-trust-gate requires --cnn-model')
            if not np.isfinite(args.cnn_trust_gate) or not 0 <= args.cnn_trust_gate <= 1:
                raise ValueError('--cnn-trust-gate must be finite and in [0, 1]')
        if args.cnn_trust_window is not None:
            if args.cnn_trust_gate is None:
                raise ValueError('--cnn-trust-window requires --cnn-trust-gate')
            if args.cnn_trust_window < 1:
                raise ValueError('--cnn-trust-window must be >= 1')
        if args.cnn_model:
            if args.cnn_trust_gate is not None and not args.cnn_card:
                model_path = Path(args.cnn_model)
                if model_path.is_dir():
                    model_path = model_path / 'model.onnx'
                if not model_path.is_file():
                    raise ValueError('CNN model does not exist')
                from primesol.branchfilter import BranchFilter
                runner = BranchFilter(model_path)
            elif args.cnn_trust_gate is not None:
                from eval_branchfilter import load_filter
                runner, _ = load_filter(args.cnn_model, args.cnn_card)
            else:
                from eval_branchfilter import load_filter
                runner, threshold = load_filter(args.cnn_model, args.cnn_card)
        model = None
        if args.weights:
            if not Path(args.weights).is_file():
                raise ValueError('Detector checkpoint does not exist')
            from ultralytics import YOLO
            model = YOLO(args.weights)
        with ExitStack() as resources:
            detector = None
            if args.hef:
                # HailoRT otherwise creates hailort.log in the working directory.
                os.environ['HAILORT_LOGGER_PATH'] = 'NONE'
                from primesol.hailo_detect import HailoDetector
                detector = resources.enter_context(HailoDetector(args.hef, score_calibration=args.hef_score_calibration, classes=args.hailo_class, inflight=0 if args.hailo_sync else args.hailo_inflight))
            run_pipeline(args.source, model=model, cache=args.cache, detector=detector,
                         cnn=runner, cnn_threshold=threshold, cnn_trust_gate=args.cnn_trust_gate,
                         cnn_trust_window=args.cnn_trust_window,
                         cloud_enabled=args.cloud,
                         device=args.device, imgsz=args.imgsz, max_frames=args.max_frames,
                         decoder=args.decoder, camera_correction=args.camera_correction,
                         motion_bridge=args.motion_bridge, active_velocity_evidence=args.active_velocity_evidence,
                         output_min_support_s=args.output_min_support_s, realtime=args.realtime,
                         output_min_support_frames=args.output_min_support_frames)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
