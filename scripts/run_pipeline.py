#!/usr/bin/env python3
"""Video -> YOLO or Hailo -> optional CNN -> sky ID recovery -> six-column MOT + radar MP4.

Cloud is experimental and disabled by default. --cache replays existing detections
and camera transforms for an offline demo; its timing is not inference speed.
"""
import argparse
import colorsys
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.branchfilter import FrameBuffer
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.stabilize import CameraMotion
from primesol.video_stream import VideoFrames
from eval_idlayer import load_cache


def color(identity):
    return tuple(int(v * 255) for v in colorsys.hsv_to_rgb(identity * .61803398875 % 1, .7, 1)[::-1])


def overlay(frame, tracks, tracker, transform, camera_correction="on", target_size=None):
    """Render readable HUD at output size; keep all tracking geometry in source pixels."""
    source_h, source_w = frame.shape[:2]
    image = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA) if target_size and target_size != (source_w,source_h) else frame.copy()
    h, w = image.shape[:2]
    pixel_scale = np.array([w/source_w,h/source_h,w/source_w,h/source_h])
    for track in tracks:
        a, b, c, d = np.rint(track.xyxy * pixel_scale).astype(int)
        cv2.rectangle(image, (a, b), (c, d), color(track.track_id), 2)
        cv2.putText(image, f'ID {track.track_id}', (max(0, a), max(16, b-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color(track.track_id), 2)
    rw, rh = min(300, w // 2), min(210, h // 2)
    if rw < 80 or rh < 60:
        return image
    radar = np.full((rh, rw, 3), 24, np.uint8)
    corners = np.array([[0, 0], [source_w, 0], [source_w, source_h], [0, source_h]]) @ transform[:, :2].T + transform[:, 2]
    states = [t for t in tracker.tracks if t.status in ('active', 'lost')]
    positions = np.array([t.x[:2] for t in states]).reshape(-1, 2)
    points = np.concatenate((corners, positions))
    low, high = points.min(0), points.max(0)
    scale = min((rw-20) / max(1, high[0]-low[0]), (rh-45) / max(1, high[1]-low[1]))
    def project(xy):
        return np.rint((xy-(low+high)/2)*scale + [rw/2, (rh+20)/2]).astype(int)
    cv2.polylines(radar, [project(corners)], True, (150, 150, 150), 1)
    for track in states:
        point = tuple(project(track.x[:2]))
        cv2.circle(radar, point, 4, color(track.id), -1 if track.status == 'active' else 1)
        cv2.putText(radar, str(track.id), (point[0]+5, point[1]), cv2.FONT_HERSHEY_SIMPLEX, .4, color(track.id), 1)
    cv2.putText(radar, ('SKY' if camera_correction == 'on' else 'IMAGE') + ' RADAR | seen / predicted', (7, 21), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,230,230), 1)
    # Rings are tracker predictions, never additional detections or output rows.
    image[h-rh:h, w-rw:w] = radar
    return image


@contextmanager
def _staged_output(temporary, destination):
    """Publish the completed file after the decoder and writer close successfully."""
    try:
        yield temporary
        temporary.replace(destination)
    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f'Could not remove {temporary.name}: {cleanup_error}')
        raise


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


def run_pipeline(source, output, *, model=None, cache=None, detector=None, cnn=None, cnn_threshold=None,
                 cloud_enabled=False, demo=None, device='cpu', imgsz=832, max_frames=0, decoder='auto', demo_height=720, camera_correction='off', dump_detections=None, motion_bridge='off', active_velocity_evidence='off', output_min_support_s=0.0):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (demo and Path(demo).resolve() in (source.resolve(), output.resolve())):
        raise ValueError('Source, MOT output and demo must have different paths')
    if dump_detections and Path(dump_detections).resolve() in {
            Path(p).resolve() for p in (source, output, demo, cache) if p is not None}:
        raise ValueError('Detection dump must have a separate path')
    dump = DetectionDump() if dump_detections else None
    if sum(value is not None for value in (model, cache, detector)) != 1:
        raise ValueError('Provide exactly one YOLO model, Hailo detector or detection cache')
    if demo_height < 0:
        raise ValueError('demo-height must be nonnegative')
    if camera_correction not in ('on','off'):
        raise ValueError('camera-correction must be on or off')
    if motion_bridge not in ('on', 'off'):
        raise ValueError('motion-bridge must be on or off')
    if active_velocity_evidence not in ('on', 'off'):
        raise ValueError('active-velocity-evidence must be on or off')
    if not np.isfinite(output_min_support_s) or output_min_support_s < 0:
        raise ValueError('output-min-support-s must be finite and nonnegative')
    if cnn is not None and (cnn_threshold is None or not 0 <= cnn_threshold <= 1):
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
                        output_min_support_s=output_min_support_s)
    cloud = None
    if cloud_enabled:
        from primesol.cloud_term import CloudReentryTerm
        cloud = CloudReentryTerm(fps, width, height)
        cfg.reentry_terms = [cloud]
    tracker = SkyTracker(fps, width, height, cfg)
    motion = CameraMotion(fps=fps) if camera_correction == 'on' else None
    buffer = FrameBuffer()
    cached = {}
    if data is not None:
        for index in np.unique(data['frame_index']):
            mask = data['frame_index'] == index
            cached[int(index)] = np.column_stack((data['boxes'][mask], data['scores'][mask]))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    render_height = max(2,(min(height,demo_height) if demo_height else height)//2*2)
    render_width = max(2,round(width*render_height/height/2)*2)
    rows, identities, frame_num, capped, rejected = 0, set(), 0, 0, 0
    frame_times = []
    stage_times = {key: [] for key in ('decode','detector','stabilize','cnn','track','write','render')}
    start = time.perf_counter()
    with ExitStack() as outputs, ExitStack() as resources:
        resources.callback(cap.release)
        temporary = outputs.enter_context(_staged_output(output.with_name(output.name + '.partial'), output))
        if dump is not None:
            dump_path = Path(dump_detections)
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            dump_temp = outputs.enter_context(_staged_output(dump_path.with_name(dump_path.name + '.partial'), dump_path))
        frames = resources.enter_context(VideoFrames(cap, source, width, height, decoder, max_frames))
        packets = detector.stream(frames,threshold=cfg.lo) if detector is not None and hasattr(detector,'stream') else frames
        if hasattr(packets,'close'):
            resources.callback(packets.close)
        if demo:
            demo = Path(demo)
            demo.parent.mkdir(parents=True, exist_ok=True)
            demo_temp = outputs.enter_context(_staged_output(demo.with_name(demo.stem + '.partial.mp4'), demo))
            writer = cv2.VideoWriter(str(demo_temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (render_width, render_height))
            resources.callback(writer.release)
            if not writer.isOpened():
                raise ValueError('Cannot open demo video writer')
        buffered_output = []
        with temporary.open('w') as handle:
            for packet in packets:
                frame_start = packet.started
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
                stage_start = time.perf_counter()
                for track in tracks:
                    line = track.to_mot(img_w=width, img_h=height)
                    if line is not None:
                        if cfg.output_min_support_s:
                            buffered_output.append((track.frame, track.track_id, line))
                        else:
                            handle.write(line + '\n')
                        rows += 1
                        identities.add(track.track_id)
                stages['write'] = (time.perf_counter() - stage_start) * 1000
                if writer:
                    stage_start = time.perf_counter()
                    annotated = overlay(image, tracks, tracker, transform, camera_correction,
                                        target_size=(render_width,render_height))
                    writer.write(annotated)
                    stages['render'] = (time.perf_counter() - stage_start) * 1000
                for key, value in stages.items():
                    stage_times[key].append(value)
                frame_times.append((time.perf_counter() - frame_start) * 1000)
            if cfg.output_min_support_s:
                handle.writelines(line + '\n' for _, _, line in sorted(buffered_output))
        if not frame_num:
            raise ValueError('Source video contained no decoded frames')
        if expected_frames is not None and data is None:
            # OpenCV counts may be approximate (especially variable-rate media).
            # Catch substantial premature EOF without rejecting small header drift.
            expected = min(max_frames, expected_frames) if max_frames else expected_frames
            tolerance = max(2, int(np.ceil(expected * .01)))
            if frame_num + tolerance < expected:
                raise ValueError(f'Video ended early: decoded {frame_num}, expected approximately {expected} frames')
        if data is not None and not max_frames and frame_num != len(data['frames']):
            raise ValueError('Video ended before detection cache')
        if dump is not None:
            dump.save(dump_temp, width, height, fps)
    elapsed = time.perf_counter() - start
    summary = {'frames': frame_num, 'rows': rows, 'predicted_ids': len(identities),
               'seconds': elapsed, 'processing_fps': frame_num / elapsed,
               'frame_latency_ms': {'mean': float(np.mean(frame_times)), 'p50': float(np.percentile(frame_times,50)),
                                    'p95': float(np.percentile(frame_times,95)), 'max': float(np.max(frame_times))},
               'stage_ms': {key: {'mean': float(np.mean(values)), 'p95': float(np.percentile(values,95))}
                            for key,values in stage_times.items()},
               'decoder': decoder, 'camera_correction': camera_correction, 'demo_size': [render_width,render_height] if demo else None,
               'latency_scope': 'frame read start through ordered MOT write and optional encode; includes inference/consumer queues',
               'stage_timing': 'Async detector submit/completion latency overlaps decode and tracking; stages are not additive in async mode.',
               'mode': 'cached replay' if data is not None else 'detector inference',
               'includes': 'video decode, detection (in inference mode), stabilization when enabled (in inference mode), optional CNN/cloud, tracking, MOT write and optional MP4 encode',
               'hardware': f'{platform.system()} {platform.machine()}', 'device': 'hailo' if detector is not None else device,
               'detector': detector.metadata() if detector is not None else {'backend': 'cache' if data is not None else 'ultralytics'},
               'cnn_enabled': cnn is not None, 'cnn_rejected': rejected, 'cnn_capped': capped,
               'active_velocity_evidence': active_velocity_evidence, 'output_min_support_s': output_min_support_s,
               'motion_bridge': motion_bridge, 'cloud_enabled': cloud_enabled, 'source_fps': fps, 'source_frame_count_hint': expected_frames, 'reentries': tracker.reentries}
    output.with_suffix(output.suffix + '.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--weights', help='Local YOLO checkpoint; never trained here')
    choice.add_argument('--hef', help='Pi Hailo HEF with RGB NHWC input and native by-class NMS')
    parser.add_argument('--hailo-inflight', type=int, default=4, help='Bounded ordered Hailo async requests, 1..16; default 4')
    parser.add_argument('--hef-score-calibration', help='Optional HEF-hash-bound detector score JSON; default off')
    parser.add_argument('--hailo-sync', action='store_true', help='Diagnostic serial Hailo inference')
    parser.add_argument('--decoder', choices=['auto','opencv','ffmpeg'], default='auto', help='auto preserves OpenCV decoding; FFmpeg is an explicit comparison option')
    parser.add_argument('--hailo-class', type=int, action='append', help='Optional HEF class index, repeatable; all classes by default')
    choice.add_argument('--cache', help='Offline detection/transform NPZ matching source exactly')
    parser.add_argument('--dump-detections', help='Lossless NPZ of ordered inputs consumed by tracker, after optional CNN; class is not consumed')
    parser.add_argument('--out', required=True, help='Six-column MOT output')
    parser.add_argument('--cnn-model', help='Opt-in validated temporal CNN ONNX')
    parser.add_argument('--cnn-card', help='Frozen Fara-val model card beside ONNX by default')
    parser.add_argument('--cloud', action='store_true', help='Experimental cloud; worsened current practice IDF1')
    parser.add_argument('--demo', help='Write annotated radar MP4 backup')
    parser.add_argument('--camera-correction', choices=['on','off'], default='off', help='CameraMotion correction; off follows the shared default, on restores stabilization')
    parser.add_argument('--motion-bridge', choices=['on', 'off'], default='off', help='Experimental short-gap re-entry motion bridge; default off')
    parser.add_argument('--active-velocity-evidence', choices=['on', 'off'], default='off', help='Experimental measured active velocity evidence; default off')
    parser.add_argument('--output-min-support-s', type=float, default=0.0, help='Measured support before releasing buffered output in seconds; default 0')
    parser.add_argument('--demo-height', type=int, default=720, help='Maximum encoded height after source-coordinate overlay; 0 preserves full resolution')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=832)
    parser.add_argument('--max-frames', type=int, default=0, help='Explicit preview limit; zero means complete video')
    args = parser.parse_args(argv)
    if args.max_frames < 0 or args.imgsz <= 0 or not 1 <= args.hailo_inflight <= 16 or args.demo_height < 0:
        parser.error('max-frames must be nonnegative, imgsz positive and hailo-inflight within [1,16], demo-height nonnegative')
    try:
        runner, threshold = None, None
        if args.hef_score_calibration and not args.hef:
            raise ValueError('--hef-score-calibration requires --hef')
        if args.hailo_class is not None and not args.hef:
            raise ValueError('--hailo-class requires --hef')
        if args.cnn_card and not args.cnn_model:
            raise ValueError('--cnn-card requires --cnn-model')
        if args.cnn_model:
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
                from primesol.hailo_detect import HailoDetector
                detector = resources.enter_context(HailoDetector(args.hef, score_calibration=args.hef_score_calibration, classes=args.hailo_class, inflight=0 if args.hailo_sync else args.hailo_inflight))
            summary = run_pipeline(args.source, args.out, model=model, cache=args.cache, detector=detector, cnn=runner,
                                   cnn_threshold=threshold, cloud_enabled=args.cloud, demo=args.demo,
                                   device=args.device, imgsz=args.imgsz, max_frames=args.max_frames, decoder=args.decoder, demo_height=args.demo_height, camera_correction=args.camera_correction, dump_detections=args.dump_detections, motion_bridge=args.motion_bridge, active_velocity_evidence=args.active_velocity_evidence, output_min_support_s=args.output_min_support_s)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
