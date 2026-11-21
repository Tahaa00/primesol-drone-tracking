#!/usr/bin/env python3
"""GT-box-only oracle caches for unchanged tracker replay (reused practice data, not blind).

No identity is written to the NPZ. GT identity is used only to keep synthetic miss
bursts on a continuous trajectory. Coordinates use the raw GT convention, as do
Track.to_mot outputs; the evaluator subtracts one from BOTH GT and prediction.
Gaussian jitter parameters are standard deviations, not hard bounds.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_idlayer import load_cache

LEVELS = ('L0', 'L1', 'L2', 'L3', 'L0+misses-only', 'L0+FPs-only')


def read_gt(path, n_frames):
    rows = np.loadtxt(path, delimiter=',', ndmin=2)
    if rows.shape[1] < 6 or not np.isfinite(rows[:, :6]).all():
        raise ValueError('GT must contain finite frame,id,x,y,w,h columns')
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    if np.any(rows[:, :2] != np.floor(rows[:, :2])) or np.any((rows[:, 0] < 1) | (rows[:, 0] > n_frames)) or np.any(rows[:, 4:6] <= 0):
        raise ValueError('Invalid GT frames, IDs or sizes')
    if len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError('Duplicate frame/identity in GT')
    return rows


def streams(seed, name):
    digest = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
    return [np.random.default_rng(s) for s in np.random.SeedSequence([seed, digest]).spawn(3)]


def miss_mask(rows, width, height, level, rng):
    """2% independent singles plus weighted bursts, calibrated to requested recall.

    Burst starts near a border (5% of frame) or with either side <20px have
    three times the sampling weight. Bursts stop at visibility gaps. A final
    one/two-row budget remainder is left intact rather than inventing a burst.
    """
    target = round(len(rows) * {'L1': .05, 'L2': .10, 'L3': .15}[level])
    missed = np.zeros(len(rows), dtype=bool)
    single = rng.choice(len(rows), min(round(len(rows) * .02), target), replace=False)
    missed[single] = True
    xy, wh = rows[:, 2:4], rows[:, 4:6]
    risky = ((xy <= [.05 * width, .05 * height]).any(axis=1)
             | ((xy + wh) >= [.95 * width, .95 * height]).any(axis=1)
             | (wh < 20).any(axis=1))
    by_track = {}
    for i, row in enumerate(rows):
        by_track.setdefault(int(row[1]), {})[int(row[0])] = i
    attempts = 0
    while target - missed.sum() >= 3 and attempts < len(rows) * 30:
        attempts += 1
        weights = np.where(missed, 0., np.where(risky, 3., 1.))
        start = int(rng.choice(len(rows), p=weights / weights.sum()))
        maximum = 15 if level == 'L1' else (30 if risky[start] else 20)
        if level == 'L3':
            maximum = 30
        length = int(rng.integers(3, min(maximum, target - missed.sum()) + 1))
        frame, identity = map(int, rows[start, :2])
        indices = []
        for f in range(frame, frame + length):
            i = by_track[identity].get(f)
            if i is None or missed[i]:
                break
            indices.append(i)
        if len(indices) >= 3:
            missed[indices] = True
    return missed, len(single)


def jitter_boxes(boxes, rng, multiplier=1.):
    wh = boxes[:, 2:] - boxes[:, :2]
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    centres += rng.normal(0, .03 * multiplier, wh.shape) * wh
    wh *= np.maximum(.1, 1 + rng.normal(0, .05 * multiplier, wh.shape))
    return np.column_stack((centres - wh / 2, centres + wh / 2))


def false_positives(rows, meta, level, rng):
    n, fps = int(meta['n_frames']), float(meta['fps'])
    width, height = int(meta['width']), int(meta['height'])
    frames, boxes, scores = [], [], []

    def append(frame, box, score):
        frames.append(frame); boxes.append(box); scores.append(score)

    branch_count = {'L1': 0, 'L2': 2, 'L3': 3}[level]
    for _ in range(branch_count):
        wh = rows[int(rng.integers(len(rows))), 4:6].copy()
        wh = np.minimum(wh, [width / 3, height / 3])
        centre = rng.uniform([wh[0] / 2, height / 2 + wh[1] / 2], [width - wh[0] / 2, height - wh[1] / 2])
        base = np.r_[centre - wh / 2, centre + wh / 2]
        visible = np.zeros(n, dtype=bool)
        # Disjoint intervals until approximately 30% occupancy per branch.
        while visible.sum() < round(.3 * n):
            start = int(rng.integers(n))
            end = min(n, start + int(rng.integers(10, 61)))
            remaining = round(.3 * n) - visible.sum()
            available = np.flatnonzero(~visible[start:end])[:remaining] + start
            visible[available] = True
        for frame in np.flatnonzero(visible) + 1:
            displacement = rng.normal(0, .01, 2) * wh
            append(int(frame), base + np.tile(displacement, 2), float(rng.uniform(.5, .95)))
    rate = {'L1': 2, 'L2': 5, 'L3': 10}[level]
    random_events = int(rng.poisson(rate * n / fps / 60))
    for _ in range(random_events):
        wh = rows[int(rng.integers(len(rows))), 4:6].copy()
        wh = np.minimum(wh, [width / 3, height / 3])
        centre = rng.uniform(wh / 2, np.array([width, height]) - wh / 2)
        base = np.r_[centre - wh / 2, centre + wh / 2]
        start = int(rng.integers(1, n + 1))
        length = int(rng.integers(1, 6 if level == 'L1' else 11))
        for frame in range(start, min(n + 1, start + length)):
            append(frame, base.copy(), float(rng.uniform(.5, .95)))
    return frames, boxes, scores, random_events, branch_count


def generate(gt, template, output, level='L0', seed=0):
    if level not in LEVELS or seed < 0:
        raise ValueError('Invalid level or negative seed')
    data = load_cache(Path(template))
    rows = read_gt(gt, int(data['n_frames']))
    if not len(rows):
        raise ValueError('GT contains no boxes')
    miss_rng, box_rng, fp_rng = streams(seed, Path(template).stem)
    base = 'L2' if level.startswith('L0+') else level
    missed = np.zeros(len(rows), dtype=bool)
    singles = 0
    if level not in ('L0', 'L0+FPs-only'):
        missed, singles = miss_mask(rows, int(data['width']), int(data['height']), base, miss_rng)
    boxes = np.column_stack((rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]))
    scores = np.full(len(rows), .90)
    low_count = 0
    if level in ('L1', 'L2', 'L3'):
        boxes = jitter_boxes(boxes, box_rng, 2 if level == 'L3' else 1)
        scores = box_rng.uniform(.5, .95, len(rows))
        fraction = {'L1': 0., 'L2': .10, 'L3': .15}[level]
        kept = np.flatnonzero(~missed)
        low = box_rng.choice(kept, round(fraction * len(kept)), replace=False)
        scores[low] = box_rng.uniform(.10, .30, len(low))
        low_count = len(low)
    frames = rows[~missed, 0].astype(np.int64)
    boxes, scores = boxes[~missed], scores[~missed]
    fp_frames, fp_boxes, fp_scores, events, branches = [], [], [], 0, 0
    if level not in ('L0', 'L0+misses-only'):
        fp_frames, fp_boxes, fp_scores, events, branches = false_positives(rows, data, base, fp_rng)
    frames = np.r_[frames, np.array(fp_frames, dtype=np.int64)]
    boxes = np.vstack((boxes, np.array(fp_boxes).reshape(-1, 4)))
    scores = np.r_[scores, fp_scores]
    # Clip noisy boxes only; L0 retains exact supplied GT boxes.
    if level in ('L1', 'L2', 'L3'):
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, int(data['width']))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, int(data['height']))
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    order = np.argsort(frames[valid], kind='stable')
    data.update(frame_index=frames[valid][order], boxes=boxes[valid][order], scores=scores[valid][order])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    load_cache(Path(output))
    stats = dict(level=level, seed=seed, gt_boxes=len(rows), retained_tp=int((~missed).sum()),
                 tp_retention=float((~missed).mean()), single_misses=singles,
                 low_score_tp=low_count, fp_boxes=len(fp_frames), random_fp_events=events,
                 branch_boxes=branches, cache_detections=len(data['boxes']))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gt', required=True, type=Path)
    parser.add_argument('--template', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--level', choices=LEVELS, default='L0')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(generate(args.gt, args.template, args.out, args.level, args.seed), indent=2))


if __name__ == '__main__':
    main()
