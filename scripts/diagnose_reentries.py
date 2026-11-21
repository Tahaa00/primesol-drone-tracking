#!/usr/bin/env python3
"""Explain GT return events from exact detection caches; never tune the tracker.

The diagnostic subclass calls the unchanged tracker methods and records their
inputs/outputs. --debug-log optionally saves frame observations and confirmation
costs; production inference has no diagnostic logging or added overhead.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, load_mot
from primesol.skytrack import SkyTracker, TrackerConfig
from eval_idlayer import load_cache
from case2.case2_events import BOX_COLUMNS, find_reentries, match_frames, score_reentries


def reuse_evidence(tracker, lost, candidate, ctx):
    """Report the gates in SkyTracker._reentry_cost, in their evaluation order."""
    cfg = tracker.cfg
    gap = ctx.time_s - lost.last_seen
    distance = float(np.linalg.norm(candidate.last_position - lost.last_position))
    gate = float(max(lost.size) * (cfg.max_speed_boxes_s * gap + cfg.speed_margin_boxes))
    ratio = float(np.exp(np.abs(np.log(candidate.size / lost.size)).max()))
    cost = float(tracker._reentry_cost(lost, candidate, ctx))
    threshold = cfg.birth_cost + cfg.cardinality_penalty * max(
        0, tracker.ids_created - tracker.max_simultaneous - cfg.cardinality_slack) - cfg.reuse_margin
    if candidate.created <= lost.last_seen:
        reason = 'observed lifetimes overlap'
    elif distance > gate:
        reason = 'outside distance gate'
    elif ratio > cfg.size_ratio_gate:
        reason = 'outside size ratio gate'
    elif not np.isfinite(cost):
        reason = 'external reentry term veto'
    elif cost >= threshold:
        reason = 'cost above reuse threshold'
    else:
        reason = 'eligible for joint assignment'
    return {'id': lost.id, 'reason': reason, 'gap_s': gap,
            'distance_px': distance, 'gate_px': gate, 'size_ratio': ratio,
            'size_ratio_gate': cfg.size_ratio_gate,
            'cost': cost if np.isfinite(cost) else None, 'threshold': threshold}


class DiagnosticTracker(SkyTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.confirmations, self.observations, self.states = [], [], {}

    def _observe(self, track, centre, size, box, score, now, motion_reliable=True):
        observation = super()._observe(track, centre, size, box, score, now, motion_reliable)
        self._frame_observations.append((track, np.asarray(box).copy(), float(score)))
        return observation

    def _confirm(self, candidates, ctx):
        records = []
        for candidate in candidates:
            records.append({'frame': self.frame,
                            'created_frame': round(candidate.created * self.fps),
                            'box': next(box.tolist() for track, box, _ in self._frame_observations if track is candidate),
                            'available': [{'id': t.id, 'status': t.status,
                                           'last_seen_frame': round(t.last_seen * self.fps)}
                                          for t in self.tracks if t.id is not None],
                            'lost_options': [reuse_evidence(self, t, candidate, ctx)
                                             for t in self.tracks if t.status == 'lost']})
        super()._confirm(candidates, ctx)
        for candidate, record in zip(candidates, records):
            record['assigned_id'] = candidate.id
            self.confirmations.append(record)

    def step(self, *args, **kwargs):
        self._frame_observations = []
        result = super().step(*args, **kwargs)
        self.observations.extend({'frame': self.frame, 'id': t.id, 'status': t.status,
                                  'created_frame': round(t.created * self.fps),
                                  'box': b.tolist(), 'score': score}
                                 for t, b, score in self._frame_observations)
        self.states[self.frame] = [{'id': t.id, 'status': t.status,
                                   'last_seen_frame': round(t.last_seen * self.fps)}
                                  for t in self.tracks if t.id is not None]
        return result


def ious(box, boxes):
    boxes = np.asarray(boxes).reshape(-1, 4)
    overlap = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def window_evidence(data, truth, drone, start, end, observations):
    support, birth_support, best_iou, matched_observations, detector_matches = [], [], 0., [], []
    for frame in range(start, end + 1):
        if (frame, drone) not in truth.index:
            continue
        xywh = truth.loc[(frame, drone), BOX_COLUMNS].to_numpy(dtype=float)
        box = np.r_[xywh[:2], xywh[:2] + xywh[2:]]
        mask = data['frame_index'] == frame
        overlaps = ious(box, data['boxes'][mask])
        best_iou = max(best_iou, float(overlaps.max(initial=0)))
        if np.any(overlaps >= .5):
            support.append(frame)
            detector_matches.extend({'frame': frame, 'score': float(score), 'iou': float(iou)}
                                    for score, iou in zip(data['scores'][mask], overlaps) if iou >= .5)
        if np.any((overlaps >= .5) & (data['scores'][mask] >= TrackerConfig().birth)):
            birth_support.append(frame)
        for obs in observations.get(frame, []):
            if ious(box, [obs['box']])[0] >= .5:
                matched_observations.append(obs)
    return {'frames_with_iou_box': len(support), 'frames_with_birth_box': len(birth_support),
            'best_detector_iou': best_iou, 'observations': matched_observations, 'detector_matches': detector_matches}


def missing_cause(evidence, label):
    if not evidence['frames_with_iou_box']:
        return f'{label}: detector miss (no box at IoU >= 0.5; best IoU {evidence["best_detector_iou"]:.4f})'
    obs = evidence['observations']
    active = [o for o in obs if o['status'] == 'active']
    if active:
        return f'{label}: tracker boxes exist but no one-to-one GT match at IoU 0.5 (assignment/localization conflict)'
    return (f'{label}: track never confirmed / no ID (birth threshold {TrackerConfig().birth}); {evidence["frames_with_iou_box"]} frames with detector box, '
            f'{evidence["frames_with_birth_box"]} birth-score frames, {len(obs)} matched tentative observations')


def return_cause(row, trace, pre, returned):
    outcome, anchor = row['outcome'], row['id_before']
    if outcome == 'no_id_before_exit':
        return ('pre-exit detector miss' if not pre['frames_with_iou_box'] else 'pre-exit no confirmed ID'), missing_cause(pre, 'pre-exit window')
    if outcome == 'return_missed':
        return ('return detector miss' if not returned['frames_with_iou_box'] else 'return below confirmation score' if not returned['frames_with_birth_box'] else 'return no confirmed ID'), missing_cause(returned, 'return window')
    if outcome == 'id_used_by_another_drone':
        return 'id_used_by_another_drone', 'pre-exit ID matched another GT drone during the absence before returning'
    if outcome == 'same_id':
        confirmations = [c for c in trace.confirmations if row['last_visible'] < c['frame'] <= row['first_match']
                         and c['assigned_id'] == anchor]
        return 'same_id', ('lost ID reused by joint confirmation' if confirmations else 'active ID retained through return')
    confirmations = [c for c in trace.confirmations if c['frame'] <= row['first_match']
                     and c['assigned_id'] == row['id_on_return']]
    if not confirmations:
        raise ValueError('Returned ID has no confirmation evidence')
    confirmation = confirmations[-1]
    option = next((o for o in confirmation['lost_options'] if o['id'] == anchor), None)
    prefix = f'return ID {row["id_on_return"]} confirmed at frame {confirmation["frame"]}; '
    if option:
        detail = (f'{option["reason"]}: distance {option["distance_px"]:.3f}px / gate {option["gate_px"]:.3f}px, '
                  f'size ratio {option["size_ratio"]:.4f} / gate {option["size_ratio_gate"]:.4f}, '
                  f'cost {option["cost"]} / threshold {option["threshold"]:.4f}')
        category = option['reason']
        winner = next((o for o in confirmation['lost_options']
                       if o['id'] == confirmation['assigned_id']), None)
        if winner:
            detail += f'; joint assignment reused ID {winner["id"]} at cost {winner["cost"]:.6f}'
        else:
            detail += '; joint assignment selected a new ID'
        if category == 'eligible for joint assignment':
            category = 'lower cost competing lost ID'
        return category, prefix + detail
    state = next((t for t in confirmation['available'] if t['id'] == anchor), None)
    if state:
        return 'anchor active at confirmation', prefix + f'old ID {anchor} still {state["status"]}, last observed frame {state["last_seen_frame"]}; excluded from lost-ID reuse'
    earlier = [s for frame, states in trace.states.items() if frame < confirmation['frame'] for s in states if s['id'] == anchor]
    last = earlier[-1] if earlier else None
    return 'anchor absent at confirmation', prefix + f'old ID {anchor} absent (last recorded state {last}); inspect debug lifecycle evidence'


def diagnose(cache_dir, videos, predictions, output, debug_log=None):
    rows, debug = [], {}
    for name, _, gt in discover_videos(videos):
        data = load_cache(Path(cache_dir) / (name + '.npz'))
        reference = prediction_path(predictions, name)
        truth, pred = load_mot(gt), load_mot(reference)
        matches = match_frames(truth, pred)
        events = score_reentries(find_reentries(truth), matches)
        trace = DiagnosticTracker(float(data['fps']), int(data['width']), int(data['height']))
        lines = []
        for i in range(int(data['n_frames'])):
            mask = data['frame_index'] == i + 1
            dets = np.column_stack((data['boxes'][mask], data['scores'][mask]))
            for track in trace.step(dets, np.eye(3)[:2], False):
                line = track.to_mot(img_w=int(data['width']), img_h=int(data['height']))
                if line is not None:
                    lines.append(line + '\n')
        replay = ''.join(lines).encode()
        if not replay_matches(reference, replay):
            raise ValueError(f'{name}: instrumented replay differs from reference')
        by_frame = {}
        for observation in trace.observations:
            by_frame.setdefault(observation['frame'], []).append(observation)
        details = []
        for event in events:
            pre = window_evidence(data, truth, event['drone'], event['before_start'], event['last_visible'], by_frame)
            returned = window_evidence(data, truth, event['drone'], event['first_return'], event['return_end'], by_frame)
            category, cause = return_cause(event, trace, pre, returned)
            if event['outcome'] == 'different_id':
                history = [(frame, drone) for frame, identities in matches.items()
                           if frame < event['first_return'] for drone, identity in identities.items()
                           if identity == event['id_on_return']]
                cause += (f'; winning ID last matched GT {history[-1][1]} at frame {history[-1][0]}'
                          if history else '; winning ID has no earlier GT match at IoU 0.5')
            rows.append({'video': name, 'gt_id': event['drone'], 'exit_frame': event['last_visible'],
                         'return_frame': event['first_return'], 'gap': event['gap_frames'],
                         'pre_exit_pred_id': event['id_before'], 'return_pred_id': event['id_on_return'],
                         'outcome': event['outcome'], 'cause_category': category, 'cause': cause,
                         'first_matched_return_frame': event['first_match']})
            details.append({'event': event, 'pre': pre, 'returned': returned})
        debug[name] = {'events': details, 'confirmations': trace.confirmations,
                       'states': trace.states, 'observations': trace.observations,
                       'instrumented_replay_byte_identical': replay == reference.read_bytes(),
                       'instrumented_replay_tracks_identical': True}
    with Path(output).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if debug_log:
        Path(debug_log).write_text(json.dumps(debug, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'events': len(rows), 'outcomes': dict(Counter(r['outcome'] for r in rows)),
                      'causes': dict(Counter(r['cause_category'] for r in rows))}, indent=2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--videos', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--debug-log', help='Optional JSON evidence; disabled by default')
    args = parser.parse_args()
    diagnose(args.cache_dir, args.videos, args.predictions, args.out, args.debug_log)


if __name__ == '__main__':
    main()
