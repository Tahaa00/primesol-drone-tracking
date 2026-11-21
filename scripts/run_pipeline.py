#!/usr/bin/env python3
"""Video -> YOLO or Hailo -> optional CNN -> sky ID recovery -> six-column MOT + radar MP4.

Cloud is experimental and disabled by default. --cache replays existing detections
and camera transforms for an offline demo; its timing is not inference speed.
"""
import argparse
import colorsys
from contextlib import ExitStack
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
from eval_idlayer import load_cache


def color(identity):
    return tuple(int(v * 255) for v in colorsys.hsv_to_rgb(identity * .61803398875 % 1, .7, 1)[::-1])


def overlay(frame, tracks, tracker, transform):
    """Draw observed boxes and a sky-coordinate mini-map; never invent boxes."""
    image = frame.copy()
    h, w = image.shape[:2]
    for track in tracks:
        a, b, c, d = np.rint(track.xyxy).astype(int)
        cv2.rectangle(image, (a, b), (c, d), color(track.track_id), 2)
        cv2.putText(image, f'ID {track.track_id}', (max(0, a), max(16, b-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color(track.track_id), 2)
    rw, rh = min(300, w // 2), min(210, h // 2)
    if rw < 80 or rh < 60:
        return image
    radar = np.full((rh, rw, 3), 24, np.uint8)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ transform[:, :2].T + transform[:, 2]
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
        cv2.putText(radar, str(track.id), (point[0]+5, point[1]), cv2.FONT_HERSHEY_SIMPLEX, .35, color(track.id), 1)
    cv2.putText(radar, 'SKY RADAR | dots: seen / rings: lost', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .32, (230,230,230), 1)
    # Rings are tracker predictions, never additional detections or output rows.
    image[h-rh:h, w-rw:w] = radar
    return image


def run_pipeline(source, output, *, model=None, cache=None, detector=None, cnn=None, cnn_threshold=None,
                 cloud_enabled=False, demo=None, device='cpu', imgsz=832, max_frames=0):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (demo and Path(demo).resolve() in (source.resolve(), output.resolve())):
        raise ValueError('Source, MOT output and demo must have different paths')
    if sum(value is not None for value in (model, cache, detector)) != 1:
        raise ValueError('Provide exactly one YOLO model, Hailo detector or detection cache')
    if cnn is not None and (cnn_threshold is None or not 0 <= cnn_threshold <= 1):
        raise ValueError('CNN requires a valid frozen validation threshold')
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
    cfg = TrackerConfig()
    cloud = None
    if cloud_enabled:
        from primesol.cloud_term import CloudReentryTerm
        cloud = CloudReentryTerm(fps, width, height)
        cfg.reentry_terms = [cloud]
    tracker = SkyTracker(fps, width, height, cfg)
    motion, buffer = CameraMotion(fps=fps), FrameBuffer()
    cached = {}
    if data is not None:
        for index in np.unique(data['frame_index']):
            mask = data['frame_index'] == index
            cached[int(index)] = np.column_stack((data['boxes'][mask], data['scores'][mask]))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.partial')
    writer, demo_temp = None, None
    rows, identities, frame_num, capped, rejected = 0, set(), 0, 0, 0
    frame_times = []
    stage_times = {key: [] for key in ('decode','detector','stabilize','cnn','track','write','render')}
    start = time.perf_counter()
    try:
        if demo:
            demo = Path(demo)
            demo.parent.mkdir(parents=True, exist_ok=True)
            demo_temp = demo.with_name(demo.stem + '.partial.mp4')
            writer = cv2.VideoWriter(str(demo_temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not writer.isOpened():
                raise ValueError('Cannot open demo video writer')
        with temporary.open('w') as handle:
            while not max_frames or frame_num < max_frames:
                frame_start = time.perf_counter()
                ok, image = cap.read()
                if not ok:
                    break
                frame_num += 1
                stages = dict.fromkeys(stage_times, 0.0)
                stages['decode'] = (time.perf_counter() - frame_start) * 1000
                if image.shape[:2] != (height, width):
                    raise ValueError('Video dimensions changed during decoding')
                if data is None:
                    stage_start = time.perf_counter()
                    if detector is not None:
                        # Native adapter retains classes for diagnostics; the existing
                        # single-target SkyTracker consumes xyxy + confidence only.
                        detected = np.asarray(detector.detect(image, threshold=cfg.lo))
                        if detected.ndim != 2 or detected.shape[1] != 6 or not np.isfinite(detected).all():
                            raise ValueError('Hailo detector must return finite Nx6 xyxy,score,class rows')
                        dets = detected[:, :5]
                    else:
                        result = model.predict(image, imgsz=imgsz, conf=cfg.lo, device=device, classes=[0], verbose=False)[0]
                        boxes = result.boxes
                        dets = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())) if boxes is not None else np.empty((0, 5))
                    stages['detector'] = (time.perf_counter() - stage_start) * 1000
                    stage_start = time.perf_counter()
                    transform, blind, _ = motion.update(image, det_boxes_xyxy=dets[:, :4])
                    stages['stabilize'] = (time.perf_counter() - stage_start) * 1000
                else:
                    if frame_num > len(data['frames']):
                        raise ValueError('Video is longer than detection cache')
                    dets = cached.get(frame_num, np.empty((0, 5)))
                    transform, blind = data['T'][frame_num-1], bool(data['blind'][frame_num-1])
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
                tracks = tracker.step(dets, transform, blind)
                stages['track'] = (time.perf_counter() - stage_start) * 1000
                stage_start = time.perf_counter()
                for track in tracks:
                    line = track.to_mot(img_w=width, img_h=height)
                    if line is not None:
                        handle.write(line + '\n')
                        rows += 1
                        identities.add(track.track_id)
                stages['write'] = (time.perf_counter() - stage_start) * 1000
                if writer:
                    stage_start = time.perf_counter()
                    writer.write(overlay(image, tracks, tracker, transform))
                    stages['render'] = (time.perf_counter() - stage_start) * 1000
                for key, value in stages.items():
                    stage_times[key].append(value)
                frame_times.append((time.perf_counter() - frame_start) * 1000)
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
        if writer:
            writer.release()
            writer = None
            demo_temp.replace(demo)
        temporary.replace(output)
    finally:
        cap.release()
        if writer:
            writer.release()
        temporary.unlink(missing_ok=True)
        if demo_temp:
            demo_temp.unlink(missing_ok=True)
    elapsed = time.perf_counter() - start
    summary = {'frames': frame_num, 'rows': rows, 'predicted_ids': len(identities),
               'seconds': elapsed, 'processing_fps': frame_num / elapsed,
               'frame_latency_ms': {'mean': float(np.mean(frame_times)), 'p50': float(np.percentile(frame_times,50)),
                                    'p95': float(np.percentile(frame_times,95)), 'max': float(np.max(frame_times))},
               'stage_ms': {key: {'mean': float(np.mean(values)), 'p95': float(np.percentile(values,95))}
                            for key,values in stage_times.items()},
               'mode': 'cached replay' if data is not None else 'detector inference',
               'includes': 'video decode, detection (in inference mode), stabilization (in inference mode), optional CNN/cloud, tracking, MOT write and optional MP4 encode',
               'hardware': f'{platform.system()} {platform.machine()}', 'device': 'hailo' if detector is not None else device,
               'detector': detector.metadata() if detector is not None else {'backend': 'cache' if data is not None else 'ultralytics'},
               'cnn_enabled': cnn is not None, 'cnn_rejected': rejected, 'cnn_capped': capped,
               'cloud_enabled': cloud_enabled, 'source_fps': fps, 'source_frame_count_hint': expected_frames, 'reentries': tracker.reentries}
    output.with_suffix(output.suffix + '.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--weights', help='Local YOLO checkpoint; never trained here')
    choice.add_argument('--hef', help='Pi Hailo HEF with RGB NHWC input and native by-class NMS')
    parser.add_argument('--hailo-class', type=int, action='append', help='Optional HEF class index, repeatable; all classes by default')
    choice.add_argument('--cache', help='Offline detection/transform NPZ matching source exactly')
    parser.add_argument('--out', required=True, help='Six-column MOT output')
    parser.add_argument('--cnn-model', help='Opt-in validated temporal CNN ONNX')
    parser.add_argument('--cnn-card', help='Frozen Fara-val model card beside ONNX by default')
    parser.add_argument('--cloud', action='store_true', help='Experimental cloud; worsened current practice IDF1')
    parser.add_argument('--demo', help='Write annotated radar MP4 backup')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=832)
    parser.add_argument('--max-frames', type=int, default=0, help='Explicit preview limit; zero means complete video')
    args = parser.parse_args(argv)
    if args.max_frames < 0 or args.imgsz <= 0:
        parser.error('max-frames must be nonnegative and imgsz positive')
    try:
        runner, threshold = None, None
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
                detector = resources.enter_context(HailoDetector(args.hef, classes=args.hailo_class))
            summary = run_pipeline(args.source, args.out, model=model, cache=args.cache, detector=detector, cnn=runner,
                                   cnn_threshold=threshold, cloud_enabled=args.cloud, demo=args.demo,
                                   device=args.device, imgsz=args.imgsz, max_frames=args.max_frames)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
