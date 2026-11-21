#!/usr/bin/env python3
"""Offline possibility-cloud overlay; decoding/drawing never enters tracker code.

Use --cache SEQUENCE.npz --pd-maps PD_DIR --video VIDEO --out OUTPUT.mp4.
Cloud percentages are diagnostic posterior values, not calibrated guarantees.
Ghost dots use per-particle weight times remaining cloud mass as opacity.
"""
import argparse
import colorsys
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from eval_cloud import TrackerConfig, load_cache, replay_cache


def colour(identity):
    rgb = colorsys.hsv_to_rgb((identity * .61803398875) % 1, .65, 1)
    return tuple(int(c * 255) for c in rgb[::-1])


def text(image, value, xy, color=(245, 245, 245), scale=.55):
    (tw, th), baseline = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = xy
    cv2.rectangle(image, (x-2, y-th-3), (x+tw+2, y+baseline+2), (22, 22, 22), -1)
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def weighted_dots(image, points, weights, color, radius=3):
    """Blend in float until all dots are composited, preserving small alphas."""
    height, width = image.shape[:2]
    for (x, y), alpha in zip(points, weights):
        if not np.isfinite([x, y, alpha]).all() or not (-radius <= x < width + radius and -radius <= y < height + radius):
            continue
        x, y = int(round(x)), int(round(y))
        x0, x1, y0, y1 = max(0, x-radius), min(width, x+radius+1), max(0, y-radius), min(height, y+radius+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = ((xx-x)**2 + (yy-y)**2 <= radius**2)[..., None] * float(np.clip(alpha, 0, 1))
        region = image[y0:y1, x0:x1]
        region += mask * (np.asarray(color, float) - region)


def camera_corners(data, index):
    width, height = int(data['width']), int(data['height'])
    points = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    T = data['T'][index]
    return points @ T[:, :2].T + T[:, 2]


def radar(image, tracker, data, index, ghosts, bounds):
    height, width = image.shape[:2]
    rw, rh = min(330, width // 3), min(225, height // 3)
    inset = np.full((rh, rw, 3), (26, 23, 20), np.uint8)
    corners = camera_corners(data, index)
    active = [(t.id, t.x[:2]) for t in tracker.tracks if t.status == 'active']
    # Stable extent of the camera sweep. A few far-tail particles must not
    # collapse the current view rectangle to an unreadable subpixel dot.
    lo, hi = bounds
    span = np.maximum(hi - lo, 1)
    factor = min((rw - 28) / span[0], (rh - 55) / span[1])
    offset = np.array([rw/2, (rh+25)/2]) - (lo+hi)/2 * factor

    def project(xy):
        return np.asarray(xy) * factor + offset

    cv2.polylines(inset, [np.rint(project(corners)).astype(np.int32)], True, (175, 175, 175), 1, cv2.LINE_AA)
    layer = inset.astype(np.float32)
    for identity, group in ghosts.items():
        weighted_dots(layer, project(group['xy']), group['w'] * group['mass'], colour(identity), radius=3)
    inset = np.clip(layer, 0, 255).astype(np.uint8)
    for identity, group in ghosts.items():
        mean = np.average(group['xy'], axis=0, weights=group['w'])
        point = project(mean)
        if 5 <= point[0] < rw-5 and 28 <= point[1] < rh-28:
            xy = tuple(np.rint(point).astype(int))
            cv2.circle(inset, xy, 5, colour(identity), 1, cv2.LINE_AA)
            text(inset, f'L{identity}', (xy[0]+6, xy[1]+4), colour(identity), .32)
    for identity, point in active:
        xy = tuple(np.rint(project(point)).astype(int))
        cv2.circle(inset, xy, 4, colour(identity), -1, cv2.LINE_AA)
        text(inset, str(identity), (xy[0]+5, xy[1]-4), colour(identity), .4)
    text(inset, 'SKY RADAR (px)', (10, 19), scale=.43)
    text(inset, 'view outline | active dots | lost rings', (8, rh-9), scale=.34)
    x0, y0 = width-rw-12, height-rh-12
    image[y0:y0+rh, x0:x0+rw] = inset
    cv2.rectangle(image, (x0, y0), (x0+rw, y0+rh), (150, 150, 150), 1)


def render(args):
    data = load_cache(Path(args.cache))
    fps, width, height = float(data['fps']), int(data['width']), int(data['height'])
    cfg = TrackerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    if cfg.backfill:
        raise ValueError('Offline overlay requires backfill=false for frame-aligned boxes')
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError('Cannot open source video')
    metadata = [cap.get(p) for p in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    if not np.allclose(metadata, [fps, width, height]):
        cap.release()
        raise ValueError('Source video/cache FPS or dimensions differ')
    target_h = max(2, min(args.height, height) // 2 * 2)
    target_w = max(2, round(width * target_h / height / 2) * 2)
    scale = np.array([target_w / width, target_h / height])
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (target_w, target_h))
    if not writer.isOpened():
        cap.release()
        raise ValueError('Cannot open output MP4 writer')
    labels = {}
    sweep = np.concatenate([camera_corners(data, i) for i in range(len(data['frames']))])
    lo, hi = sweep.min(axis=0), sweep.max(axis=0)
    padding = np.maximum(hi-lo, 1) * .15
    radar_bounds = (lo-padding, hi+padding)
    stats = {'frames': 0, 'frames_with_ghosts': 0, 'reentry_labels': 0, 'ghost_ids': set(),
             'source_fps': fps, 'output_width': target_w, 'output_height': target_h,
             'cloud_enabled': not args.no_cloud, 'cloud_weight': args.cloud_weight, 'pd_maps': bool(args.pd_maps)}

    def draw(index, tracks, tracker, decisions, cache):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Video ended before cache frame {index+1}')
        image = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        ghosts = tracker.term.cloud.get_ghosts() if tracker.term else {}
        if ghosts:
            stats['frames_with_ghosts'] += 1
            stats['ghost_ids'].update(ghosts)
        inverse = np.linalg.inv(np.vstack((cache['T'][index], [0, 0, 1])))[:2]
        layer = image.astype(np.float32)
        for identity, group in ghosts.items():
            projected = (group['xy'] @ inverse[:, :2].T + inverse[:, 2]) * scale
            weighted_dots(layer, projected, group['w'] * group['mass'], colour(identity))
        image = np.clip(layer, 0, 255).astype(np.uint8)
        for decision in decisions:
            if decision['decision'] == 'reentry':
                identity = decision['chosen_id']
                probability = decision['chosen_cloud_p']
                value = f'{probability:.0%} drone {identity}' if probability is not None else f'drone {identity} re-entry'
                labels[identity] = ((index + 1) / fps + 1.0, value,
                                    np.array([decision['candidate_x1'], decision['candidate_y1']]) * scale)
                stats['reentry_labels'] += 1
        for track in tracks:
            x1, y1, x2, y2 = np.rint(track.xyxy * np.tile(scale, 2)).astype(int)
            color = colour(track.track_id)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            text(image, f'ID {track.track_id}  det {track.conf:.0%}', (max(0, x1), max(60, y1-8)), color)
            if track.track_id in labels:
                expiry, value, _ = labels[track.track_id]
                labels[track.track_id] = (expiry, value, np.array([x1, y1]))
        for identity, (expiry, value, point) in list(labels.items()):
            if (index+1) / fps >= expiry:
                del labels[identity]
            else:
                x, y = np.rint(point).astype(int)
                x = int(np.clip(x, 8, max(8, target_w-240)))
                y = int(np.clip(y+36, 82, target_h-12))
                text(image, value, (x, y), colour(identity), .7)
        title = 'SkyTracker' if args.no_cloud else f'SkyTracker + possibility cloud | lambda {args.cloud_weight:g}'
        text(image, title, (16, 26), scale=.65)
        subtitle = ('stable ID recovery | cloud disabled' if args.no_cloud else
                    'cloud % is diagnostic | ghosts fade by weight x mass')
        text(image, f'{(index+1)/fps:.1f}s | {subtitle}', (16, 49), scale=.46)
        radar(image, tracker, cache, index, ghosts, radar_bounds)
        writer.write(image)
        stats['frames'] += 1
        # Deterministic previews selected by observed events, never fixed frame IDs.
        if args.snapshots and ((ghosts and stats['frames_with_ghosts'] == 1) or any(d['decision'] == 'reentry' for d in decisions)):
            snapshots = Path(args.snapshots)
            snapshots.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(snapshots / f'frame_{index+1:06d}.jpg'), image)

    try:
        with tempfile.TemporaryDirectory(prefix='cloud-demo-') as scratch:
            prediction = Path(scratch) / 'pred.txt'
            replay_cache(args.cache, prediction, cfg, args.cloud_weight,
                         args.pd_maps, args.no_cloud, on_frame=draw)
            stats['mot_sha256'] = hashlib.sha256(prediction.read_bytes()).hexdigest()
        if cap.read()[0]:
            raise ValueError('Video has more frames than detection cache')
    finally:
        cap.release()
        writer.release()
    stats['ghost_ids'] = sorted(stats['ghost_ids'])
    output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--cache', required=True, help='Detection + camera NPZ for this video')
    p.add_argument('--out', required=True)
    p.add_argument('--pd-maps')
    p.add_argument('--cloud-weight', type=float, default=1.)
    p.add_argument('--no-cloud', action='store_true')
    p.add_argument('--config')
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--snapshots', help='Optional directory for event-triggered QA JPEGs')
    args = p.parse_args(argv)
    if args.height < 2:
        p.error('--height must be at least 2')
    try:
        render(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
