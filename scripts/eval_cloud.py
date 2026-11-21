#!/usr/bin/env python3
"""Replay cached detections with an optional weighted possibility-cloud term.

The cloud adds lambda * clip(log(P(new)/P(lost ID)), -1, 1). SkyTracker's
own costs, physical gates and birth cost remain unchanged; the cloud's new-ID
contribution is zero because old-ID evidence is expressed relative to it.
Decision inspection, GT matching, I/O and rendering are outside tracker timing.
"""
import argparse
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_idlayer import latency, load_cache
from primesol.cloud_term import CloudReentryTerm
from primesol.skytrack import SkyTracker, TrackerConfig


class WeightedCloudTerm(CloudReentryTerm):
    """Scale only the optional lost-ID cost, forwarding the existing lifecycle."""

    def __init__(self, fps, img_w, img_h, weight=1.0, **kwargs):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("cloud weight must be finite and nonnegative")
        super().__init__(fps, img_w, img_h, **kwargs)
        self.weight = float(weight)

    def cost(self, lost_track, candidate, ctx):
        # A zero-weight experiment exactly preserves baseline costs.
        return self.weight * super().cost(lost_track, candidate, ctx) if self.weight else 0.0


def load_pd_maps(directory, name, data):
    """Require one unambiguous, uint8 map sequence aligned to cache frames."""
    if directory is None:
        return None
    root = Path(directory)
    candidates = [p for p in root.rglob('*_pd.npz')
                  if p.stem == f'{name}_pd' or (p.stem == 'video_pd' and p.parent.name == name)]
    if len(candidates) != 1:
        raise ValueError(f'{name}: expected exactly one PD cache, found {len(candidates)}')
    with np.load(candidates[0], allow_pickle=False) as archive:
        maps = archive['maps']
        if maps.dtype != np.uint8 or maps.ndim != 3 or min(maps.shape[1:]) < 1:
            raise ValueError(f'{name}: PD maps must be uint8 (frames, rows, cols)')
        if len(maps) != len(data['frames']) or not np.isclose(float(archive['fps']), float(data['fps'])):
            raise ValueError(f'{name}: PD cache frame count/fps mismatch')
        for key in ('frames', 'width', 'height'):
            if key not in archive.files or not np.array_equal(archive[key], data[key]):
                raise ValueError(f'{name}: PD cache {key} mismatch or absent alignment metadata')
    return maps


def frame_detections(data):
    order = np.argsort(data['frame_index'], kind='stable')
    indices = data['frame_index'][order]
    detections = np.column_stack((data['boxes'][order], data['scores'][order]))
    boundaries = np.searchsorted(indices, np.arange(1, len(data['frames']) + 2))
    for i in range(len(data['frames'])):
        yield detections[boundaries[i]:boundaries[i + 1]]


def gt_frames(path):
    if path is None:
        return {}
    from primesol.evaluation import load_mot
    # Same loader as metric evaluation; undo its shared -1 coordinate conversion
    # for matching against the tracker's native (zero-based) image boxes.
    table = load_mot(path)
    result = {}
    for frame, group in table.groupby(level='FrameId'):
        boxes = group[['X', 'Y', 'Width', 'Height']].to_numpy(float)
        boxes[:, :2] += 1
        boxes[:, 2:] += boxes[:, :2]
        result[int(frame)] = (group.index.get_level_values('Id').to_numpy(int), boxes)
    return result


def nearest_gt(box, frame, gt):
    identities, boxes = gt.get(frame, (np.empty(0, int), np.empty((0, 4))))
    if not len(boxes):
        return None, 0.0
    intersection = np.prod(np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])), axis=1)
    area = np.prod(np.maximum(0, box[2:] - box[:2]))
    union = area + np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1) - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    index = int(np.argmax(iou))
    return (int(identities[index]) if iou[index] > 0.3 else None), float(iou[index])


def finite_json(value):
    return float(value) if np.isfinite(value) else 'inf'


class DecisionTracker(SkyTracker):
    """Read-only instrumentation around the existing joint confirmation method.

    Origin GT identity is fixed at the first valid observed match for each ID.
    Births with lost IDs are logged too, so rejected recoveries remain visible.
    No GT value is passed into assignment or used to change tracker state.
    """

    def __init__(self, *args, term=None, gt=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.term, self.gt = term, gt or {}
        self.origins, self.decisions = {}, []
        self.inspection_ns = 0

    def _confirm(self, candidates, ctx):
        if not candidates:
            return super()._confirm(candidates, ctx)
        start = time.perf_counter_ns()
        lost = [t for t in self.tracks if t.status == 'lost']
        lost_ids = [t.track_id for t in lost]
        threshold = (self.cfg.birth_cost + self.cfg.cardinality_penalty *
                     max(0, self.ids_created - self.max_simultaneous - self.cfg.cardinality_slack)
                     - self.cfg.reuse_margin)
        previous_origins = dict(self.origins)
        # Query the unmodified cloud before the assignment drops reacquired IDs.
        states = np.array([[c.cx, c.cy, c.w, c.h] for c in candidates])
        cloud_ids, probabilities = self.term.cloud.posterior(states) if self.term else ([], None)
        snapshots = []
        inverse = np.linalg.inv(np.vstack((ctx.T_img2sky, [0, 0, 1])))[:2]
        scale = np.sqrt(abs(np.linalg.det(ctx.T_img2sky[:, :2])))
        terms = self.cfg.reentry_terms
        try:
            self.cfg.reentry_terms = []
            for i, candidate in enumerate(candidates):
                centre = inverse[:, :2] @ candidate.last_position + inverse[:, 2]
                half = candidate.size / (2 * scale)
                box = np.r_[centre - half, centre + half]
                identity, iou = nearest_gt(box, ctx.frame, self.gt)
                base = {str(t.id): finite_json(SkyTracker._reentry_cost(self, t, candidate, ctx)) for t in lost}
                probs = ({str(k): float(p) for k, p in zip([*cloud_ids, 'new'], probabilities[i])}
                         if probabilities is not None else {})
                snapshots.append((identity, iou, box, base, probs))
        finally:
            self.cfg.reentry_terms = terms
        self.inspection_ns += time.perf_counter_ns() - start
        super()._confirm(candidates, ctx)
        start = time.perf_counter_ns()
        for candidate, (identity, iou, box, base, probs) in zip(candidates, snapshots):
            chosen = candidate.track_id
            reused = chosen in lost_ids
            kind = 'reentry' if reused else 'new_with_lost' if lost_ids else 'birth'
            known_gt = set(previous_origins.values())
            correct = (previous_origins.get(chosen) == identity if reused else identity not in known_gt) if identity is not None else None
            if reused and chosen not in previous_origins:
                correct = None
            top = max(probs, key=probs.get) if probs else None
            top_correct = ((identity not in known_gt) if top == 'new' else previous_origins.get(int(top)) == identity) if top is not None and identity is not None else None
            if top not in (None, 'new') and int(top) not in previous_origins:
                top_correct = None
            # Keep the two highest lost-ID hypotheses AND new, even when new
            # is not in the unconstrained top three; full probabilities retained.
            top3 = sorted(((k, p) for k, p in probs.items() if k != 'new'), key=lambda kv: -kv[1])[:2]
            if probs:
                top3.append(('new', probs['new']))
            added = {str(k): finite_json(self.term.weight * self.term.probability_cost(
                        probs[str(k)], probs['new'])) if str(k) in probs and self.term.weight else 0.0
                     for k in lost_ids} if self.term else {}
            row = {'frame': ctx.frame, 'chosen_id': chosen, 'decision': kind,
                   'lost_ids': json.dumps(lost_ids), 'gt_id': identity, 'gt_iou': iou,
                   'origin_gt_id': previous_origins.get(chosen), 'correct': correct,
                   'cloud_top3_including_new': json.dumps(top3), 'cloud_probs': json.dumps(probs),
                   'cloud_top_id': top, 'cloud_top_p': probs.get(top), 'cloud_top_correct': top_correct,
                   'chosen_cloud_p': probs.get(str(chosen) if reused else 'new'),
                   'base_costs': json.dumps(base), 'cloud_added_costs': json.dumps(added),
                   'reuse_threshold': threshold, 'candidate_x1': float(box[0]), 'candidate_y1': float(box[1]),
                   'candidate_x2': float(box[2]), 'candidate_y2': float(box[3])}
            self.decisions.append(row)
            if identity is not None:
                self.origins.setdefault(chosen, identity)
        self.inspection_ns += time.perf_counter_ns() - start

    def observe(self, tracks):
        for track in tracks:
            identity, _ = nearest_gt(track.xyxy, track.frame, self.gt)
            if identity is not None:
                self.origins.setdefault(track.track_id, identity)


def replay_cache(cache_path, prediction, cfg, weight=None, pd_dir=None, no_cloud=None, gt=None, on_frame=None):
    if no_cloud is None:
        no_cloud = weight is None and pd_dir is None
    weight = 1.0 if weight is None else weight
    data = load_cache(Path(cache_path))
    width, height, fps = int(data['width']), int(data['height']), float(data['fps'])
    maps = load_pd_maps(pd_dir, Path(cache_path).stem, data) if pd_dir and not no_cloud else None
    if cfg.reentry_terms:
        raise ValueError('Configure reentry_terms through --cloud-weight/--no-cloud only')
    term = None if no_cloud else WeightedCloudTerm(fps, width, height, weight)
    cfg = replace(cfg, reentry_terms=[] if term is None else [term])
    tracker = DecisionTracker(fps, width, height, cfg, term=term, gt=gt_frames(gt))
    durations, buffered, identities, counts = [], [], set(), {}
    with Path(prediction).open('w') as handle:
        for i, dets in enumerate(frame_detections(data)):
            previous_ns, previous_rows = tracker.inspection_ns, len(tracker.decisions)
            start = time.perf_counter_ns()
            if term is not None:
                term.set_pd_map(None if maps is None else maps[i].astype(np.float32) / 255)
            tracks = tracker.step(dets, data['T'][i], bool(data['blind'][i]))
            durations.append(max(0, time.perf_counter_ns() - start - (tracker.inspection_ns - previous_ns)) / 1e6)
            tracker.observe(tracks)
            for track in tracks:
                line = track.to_mot(img_w=width, img_h=height)
                if line is None:
                    continue
                identities.add(track.track_id)
                counts[track.frame] = counts.get(track.frame, 0) + 1
                if cfg.backfill:
                    buffered.append((track.frame, track.track_id, line))
                else:
                    handle.write(line + '\n')
            if on_frame is not None:
                on_frame(i, tracks, tracker, tracker.decisions[previous_rows:], data)
        if cfg.backfill:
            handle.writelines(line + '\n' for _, _, line in sorted(buffered))
    decisions = tracker.decisions
    reentries = [r for r in decisions if r['decision'] == 'reentry']
    row = {'video': Path(cache_path).stem, 'frames': len(data['frames']), 'width': width,
           'height': height, 'source_fps': fps, 'predicted_ids': len(identities),
           'max_simultaneous_tracks': max(counts.values(), default=0), 'frames_with_output': len(counts),
           'reentries': tracker.reentries, 'reentries_correct': sum(r['correct'] is True for r in reentries),
           'reentries_gt_unknown': sum(r['correct'] is None for r in reentries),
           'tracker': latency(durations), 'stabilizer': latency(data['stab_ms'])}
    csv_path = Path(prediction).with_suffix('.decisions.csv')
    fields = list(decisions[0]) if decisions else ['frame', 'chosen_id', 'decision', 'correct', 'cloud_top3_including_new']
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(decisions)
    return row, durations, data['stab_ms'].tolist()


def run(args):
    cfg = TrackerConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    cache_dir, out = Path(args.cache_dir), Path(args.out)
    if args.no_gt:
        sequences = [(p.stem, p, None) for p in sorted(cache_dir.glob('*.npz'))]
    else:
        from primesol.evaluation import discover_videos
        sequences = [(name, cache_dir / f'{name}.npz', gt) for name, _, gt in discover_videos(args.videos)]
        if any(gt is None for _, _, gt in sequences):
            raise ValueError('A sequence has no GT; use --no-gt for unlabelled caches')
    if not sequences:
        raise ValueError('No cache sequences found')
    pd_dir = None if args.no_cloud else args.pd_maps
    # Validate all inputs before writing outputs.
    for name, cache, _ in sequences:
        data = load_cache(cache)
        if pd_dir:
            load_pd_maps(pd_dir, name, data)
    out.mkdir(parents=True, exist_ok=True)
    rows, elapsed, stab, accumulators, names = [], [], [], [], []
    for name, cache, gt in sequences:
        prediction = out / f'{name}.txt'
        row, times, stab_ms = replay_cache(cache, prediction, cfg, args.cloud_weight, pd_dir, args.no_cloud, gt)
        rows.append(row)
        elapsed.extend(times)
        stab.extend(stab_ms)
        if gt is not None:
            from primesol.evaluation import mot_accumulator
            accumulators.append(mot_accumulator(gt, prediction))
            names.append(name)
    overall = {'video': 'OVERALL', **{key: sum(r[key] for r in rows) for key in
               ('frames', 'predicted_ids', 'reentries', 'reentries_correct', 'reentries_gt_unknown', 'frames_with_output')},
               'tracker': latency(elapsed), 'stabilizer': latency(stab)}
    if not args.no_gt:
        from primesol.evaluation import score_sequences
        scores = score_sequences(accumulators, names)
        for row in [*rows, overall]:
            row['metrics'] = scores[row['video']]
    metadata = {'hardware': f'{platform.system()} {platform.release()} {platform.machine()} CPU',
                'python': platform.python_version(), 'config': asdict(cfg), 'cloud_weight': args.cloud_weight,
                'cloud_enabled': not args.no_cloud, 'pd_maps': bool(pd_dir), 'no_gt': args.no_gt,
                'timing': 'All frames, tracker + cloud + per-frame PD conversion/setter; excludes decision inspection, GT, cache I/O, detector, stabilization, MOT writing and rendering. Not end-to-end FPS.',
                'decision_truth': 'First observed GT identity per predicted ID, nearest box IoU > 0.3. Unknown GT excluded from calibration; correct/total includes all actual ID reuses. New-with-lost decisions retained to expose rejected recoveries.'}
    result = {'metadata': metadata, 'videos': rows, 'overall': overall}
    (out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))
    return rows, overall


def add_cloud_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cloud', action='store_false', dest='no_cloud',
                      help='Enable the experimental possibility cloud (default: off)')
    mode.add_argument('--no-cloud', action='store_true', dest='no_cloud',
                      help='Disable the cloud even when experiment settings are supplied')
    parser.set_defaults(no_cloud=None)
    parser.add_argument('--cloud-weight', type=float, help='Cloud experiment weight (default when enabled: 1)')
    parser.add_argument('--pd-maps', help='Cloud experiment directory with aligned per-frame PD maps')


def parse_cloud_args(parser, argv):
    args = parser.parse_args(argv)
    # Existing experiment commands explicitly select the cloud with a weight or map.
    if args.no_cloud is None:
        args.no_cloud = args.cloud_weight is None and args.pd_maps is None
    if args.cloud_weight is None:
        args.cloud_weight = 1.0
    if not np.isfinite(args.cloud_weight) or args.cloud_weight < 0:
        parser.error('--cloud-weight must be finite and nonnegative')
    return args


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--videos')
    p.add_argument('--out', required=True)
    p.add_argument('--config', help='JSON TrackerConfig overrides; keep fixed across ablations')
    p.add_argument('--no-gt', action='store_true')
    add_cloud_options(p)
    return p


def main(argv=None):
    p = parser()
    args = parse_cloud_args(p, argv)
    if not args.no_gt and not args.videos:
        p.error('--videos is required unless --no-gt is set')
    try:
        run(args)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
