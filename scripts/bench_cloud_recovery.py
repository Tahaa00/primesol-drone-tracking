#!/usr/bin/env python3
"""Paired cloud ablation on synthetic sequences or real NPZ caches plus MOT GT.

python scripts/bench_cloud_recovery.py --out runs/cloud-development
python scripts/bench_cloud_recovery.py --seed-start 100 --out runs/cloud-fresh
python scripts/bench_cloud_recovery.py --cache-dir cache --gt-root labels --out runs/cloud-real
"""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import motmetrics as mm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from primesol.cloud import CloudConfig
from primesol.cloud_term import CloudReentryTerm
from primesol.skytrack import SkyTracker, TrackerConfig, ReentryTerm
from primesol.evaluation import load_mot
from case2.case2_events import find_reentries, match_frames, score_reentries
from eval_idlayer import load_cache
from eval_cloud import frame_detections, load_pd_maps
from bench_kalman_hungarian import hardware

BASELINE_REF = 'b84a8dd2c61b537c843040993356c32add2bc0f8'
VARIANTS = ('off', 'legacy', 'balanced_motion', 'balanced_full', 'kalman_gaussian')
SCENARIOS = ('no_loss', 'straight_return', 'turn_hidden', 'reverse_hidden',
             'two_returns', 'edge_return', 'camera_reveal', 'blind_gap',
             'new_target_near_exit', 'detection_burst', 'hidden_cross',
             'distractor_before_return')
IDENTITY = np.eye(2, 3)
METRICS = ('idf1', 'mota', 'num_switches', 'num_misses', 'num_false_positives',
           'idtp', 'idfp', 'idfn')
COUNTS = ('num_switches', 'num_misses', 'num_false_positives', 'idtp', 'idfp', 'idfn',
          'return_events', 'same_id_returns', 'different_id_returns',
          'missed_returns', 'correct_reuses', 'wrong_reuses', 'unknown_reuses',
          'unnecessary_births')


class LegacyCloudTerm(CloudReentryTerm):
    """Exact pre-fix cost policy; unchanged particle dynamics/lifecycle."""

    def cost(self, lost_track, candidate, ctx):
        row = self._row(candidate, ctx)
        identity = getattr(lost_track, 'id', getattr(lost_track, 'track_id', lost_track))
        if identity not in self._ids:
            return float('inf')
        p = float(row[self._ids.index(identity)])
        return -float(np.log(p)) if p >= 1e-6 else float('inf')


class KalmanGaussianTerm(ReentryTerm):
    """Cheap single-Gaussian control; no particles or negative observations.

    Uses the existing lost Kalman mean/covariance, the cloud's width kernel and
    uniform new prior, and the same +/-1 relative-cost budget. This is a simpler
    competing model, not a claim of identical dynamics to the particle cloud.
    """

    def __init__(self, width, height):
        self.area = width * height
        self.cfg = CloudConfig()

    def cost(self, lost, candidate, ctx):
        sigma = self.cfg.obs_sigma_k * lost.w + self.cfg.obs_sigma_floor_px
        covariance = lost.P[:2, :2] + np.eye(2) * sigma**2
        delta = candidate.x[:2] - lost.x[:2]
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0 or not np.isfinite(logdet):
            return 0.
        log_density = -math.log(2 * math.pi) - .5 * logdet
        log_density -= .5 * float(delta @ np.linalg.solve(covariance, delta))
        log_density -= .5 * (math.log(candidate.w / lost.w) / self.cfg.size_log_sigma)**2
        return float(np.clip(-math.log(self.area) - log_density, -1., 1.))


@dataclass
class Sequence:
    name: str
    fps: float
    width: int
    height: int
    detections: list
    transforms: np.ndarray
    blind: np.ndarray
    truth: pd.DataFrame
    provenance: dict
    pd_maps: np.ndarray | None = None


def mot_table(rows):
    data = pd.DataFrame(rows, columns=['FrameId', 'Id', 'X', 'Y', 'Width', 'Height'])
    data[['FrameId', 'Id']] = data[['FrameId', 'Id']].astype(int)
    data[['X', 'Y']] -= 1  # Same coordinate convention as the repository scorer.
    return data.set_index(['FrameId', 'Id'])


def actors(scenario, t):
    """Independent labelled paths; visibility is ground truth, not predictions."""
    first = np.array([230 + 65 * t, 210.])
    second = np.array([720 - 15 * t, 470.])
    visible, extra = True, []
    if scenario in ('straight_return', 'turn_hidden', 'reverse_hidden', 'blind_gap'):
        visible = not 2 <= t < 3.4
    if scenario == 'turn_hidden':
        first = np.array([230 + 65 * min(t, 2), 210 + 65 * max(0, t - 2)])
    if scenario == 'reverse_hidden':
        first = np.array([230 + 65 * min(t, 2) - 45 * max(0, t - 2), 210.])
    if scenario == 'two_returns':
        first, second = np.array([230 + 65*t, 270.]), np.array([730 - 65*t, 300.])
        visible = not 2 <= t < 3.4
    if scenario == 'hidden_cross':
        first, second = np.array([230 + 65*t, 270.]), np.array([730 - 65*t, 280.])
        visible = not 2 <= t < 4.8
    if scenario == 'edge_return':
        first = np.array([840 + 100 * min(t, 3) - 100 * max(0, t-3), 210.])
    if scenario == 'new_target_near_exit':
        visible = t < 2
        if t >= 3:
            extra = [(3, np.array([430 + 45 * (t-3), 230.]), 26., True)]
    if scenario == 'distractor_before_return':
        visible = not 2 <= t < 5
        if t >= 3.6:
            extra = [(3, np.array([450 - 35*(t-3.6), 220.]), 20., True)]
    return [(1, first, 20., visible),
            (2, second, 20., visible if scenario in ('two_returns', 'hidden_cross') else True), *extra]


def synthetic_sequence(scenario, fps, seed):
    rng = np.random.default_rng(seed)
    width, height, n = 960, 600, int(np.ceil(8 * fps))
    detections, truth = [], []
    transforms = np.tile(IDENTITY, (n, 1, 1))
    blind = np.zeros(n, bool)
    for f in range(n):
        t, boxes = f / fps, []
        if scenario == 'camera_reveal' and 2 <= t < 3.4:
            transforms[f, 0, 2] = 850
        blind[f] = scenario == 'blind_gap' and 2 <= t < 3.4
        offset = transforms[f, :, 2]
        for identity, centre, size, visible in actors(scenario, t):
            point = centre - offset
            visible = visible and np.all(point >= size/2) and np.all(point <= [width-size/2, height-size/2])
            if not visible:
                continue
            truth.append([f+1, identity, *(point-size/2), size, size])
            burst = scenario == 'detection_burst' and identity == 1 and 2 <= t < 2.4
            missed = scenario != 'no_loss' and rng.random() < .05
            if burst or missed:
                continue
            observed = point + rng.normal(0, 3, 2)
            boxes.append([*(observed-size/2), *(observed+size/2), .9])
        dets = np.array(boxes, float).reshape(-1, 5)
        detections.append(dets[rng.permutation(len(dets))])
    return Sequence(scenario, fps, width, height, detections, transforms, blind,
                    mot_table(truth), {'kind': 'synthetic', 'seed': seed})


def real_sequences(cache_dir, gt_root, camera, pd_dir=None):
    paths = sorted(Path(cache_dir).glob('*.npz'))
    if not paths:
        raise ValueError('No NPZ detection caches in cache-dir')
    sequences = []
    for path in paths:
        data = load_cache(path)
        candidates = [Path(gt_root)/f'{path.stem}.txt', Path(gt_root)/path.stem/'gt.txt',
                      Path(gt_root)/path.stem/'gt'/'gt.txt']
        found = [p for p in candidates if p.is_file()]
        if len(found) != 1:
            raise ValueError(f'{path.stem}: expected one matching GT file, found {len(found)}')
        gt = load_mot(found[0])
        if gt.empty:
            raise ValueError(f'{path.stem}: GT must contain labelled observations')
        n = int(data['n_frames'])
        frames = gt.index.get_level_values('FrameId')
        if frames.min() < 1 or frames.max() > n:
            raise ValueError(f'{path.stem}: GT frames exceed cache extent')
        if gt.index.has_duplicates:
            raise ValueError(f'{path.stem}: duplicate GT frame/ID')
        maps = load_pd_maps(pd_dir, path.stem, data) if pd_dir else None
        if maps is not None:
            maps = maps.astype(np.float32) / 255
        transforms = data['T'] if camera == 'cached' else np.tile(IDENTITY, (n, 1, 1))
        blind = data['blind'] if camera == 'cached' else np.zeros(n, bool)
        provenance = {'kind': 'real_cache', 'cache_name': path.name,
                      'cache_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'gt_sha256': hashlib.sha256(found[0].read_bytes()).hexdigest(),
                      'camera': camera, 'pd_maps': maps is not None,
                      'pd_maps_sha256': hashlib.sha256(maps.tobytes()).hexdigest() if maps is not None else None,
                      'limits': 'Caller must verify detector/checkpoint and video lineage of legacy caches.'}
        sequences.append(Sequence(path.stem, float(data['fps']), int(data['width']),
                                  int(data['height']), list(frame_detections(data)),
                                  transforms, blind, gt, provenance, maps))
    return sequences


class DecisionTracker(SkyTracker):
    """Record decisions without consulting truth or changing assignment."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decisions = []

    def _confirm(self, candidates, ctx):
        lost = {t.track_id for t in self.tracks if t.status == 'lost'}
        super()._confirm(candidates, ctx)
        for candidate in candidates:
            self.decisions.append({'frame': ctx.frame, 'id': candidate.track_id,
                                   'reuse': candidate.track_id in lost})


def decision_counts(decisions, matches):
    by_frame, origins, seen, counts = {}, {}, set(), Counter()
    for decision in decisions:
        by_frame.setdefault(decision['frame'], []).append(decision)
    for frame in sorted(set(matches) | set(by_frame)):
        inverse = {identity: truth for truth, identity in matches.get(frame, {}).items()}
        for decision in by_frame.get(frame, []):
            identity = decision['id']
            truth = inverse.get(identity)
            if decision['reuse']:
                if truth is None or identity not in origins:
                    counts['unknown_reuses'] += 1
                elif origins[identity] == truth:
                    counts['correct_reuses'] += 1
                else:
                    counts['wrong_reuses'] += 1
            elif truth is not None and truth in seen:
                counts['unnecessary_births'] += 1
        for truth, identity in matches.get(frame, {}).items():
            origins.setdefault(identity, truth)
            seen.add(truth)
    return {k: counts[k] for k in ('correct_reuses', 'wrong_reuses', 'unknown_reuses', 'unnecessary_births')}


def run_sequence(sequence, variant, motion_weight=0., particle_seed=0, prediction_path=None):
    s = sequence
    term = None
    if variant == 'legacy':
        term = LegacyCloudTerm(s.fps, s.width, s.height, seed=particle_seed)
    elif variant == 'balanced_motion':
        term = CloudReentryTerm(s.fps, s.width, s.height,
                                replace(CloudConfig(), sky_pd=0), seed=particle_seed)
    elif variant == 'balanced_full':
        term = CloudReentryTerm(s.fps, s.width, s.height, seed=particle_seed)
    elif variant == 'kalman_gaussian':
        term = KalmanGaussianTerm(s.width, s.height)
    elif variant != 'off':
        raise ValueError(f'Unknown variant {variant}')
    cfg = TrackerConfig(match_motion_weight=motion_weight, reentry_terms=[term] if term else [])
    tracker = DecisionTracker(s.fps, s.width, s.height, cfg)
    output, durations = [], []
    for i, dets in enumerate(s.detections):
        started = time.perf_counter_ns()
        if isinstance(term, CloudReentryTerm):
            grid = s.pd_maps[i] if s.pd_maps is not None and variant != 'balanced_motion' else None
            term.set_pd_map(grid)
        tracks = tracker.step(dets, s.transforms[i], bool(s.blind[i]))
        durations.append((time.perf_counter_ns()-started)/1e6)
        for track in tracks:
            line = track.to_mot(img_w=s.width, img_h=s.height)
            if line is not None:
                output.append(line)
    if prediction_path is not None:
        path = Path(prediction_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(output) + ('\n' if output else ''))
    prediction = mot_table([[float(x) for x in line.split(',')] for line in output])
    accumulator = mm.utils.compare_to_groundtruth(s.truth, prediction, 'iou', distth=.5)
    metrics = mm.metrics.create().compute(accumulator, metrics=list(METRICS)).iloc[0]
    matches = match_frames(s.truth, prediction)
    events = find_reentries(s.truth, min_gap=max(1, math.ceil(.4*s.fps)),
                            before_frames=math.ceil(s.fps), return_frames=math.ceil(s.fps))
    returns = score_reentries(events, matches)
    outcome = Counter(r['outcome'] for r in returns)
    measured = durations[10:] or durations
    return {
        'scenario': s.name, 'fps': s.fps, 'variant': variant, 'motion_weight': motion_weight,
        'particle_seed': particle_seed, 'provenance': s.provenance, 'frames': len(s.detections),
        **{k: float(metrics[k]) if k in ('idf1', 'mota') else int(metrics[k]) for k in METRICS},
        'ids_created': tracker.ids_created, 'return_events': len(returns),
        'same_id_returns': outcome['same_id'],
        'different_id_returns': outcome['different_id'] + outcome['id_used_by_another_drone'],
        'missed_returns': outcome['return_missed'] + outcome['no_id_before_exit'],
        **decision_counts(tracker.decisions, matches), 'return_details': returns,
        'tracker_ms_mean': float(np.mean(measured)), 'tracker_ms_p95': float(np.percentile(measured, 95)),
        'prediction_sha256': hashlib.sha256(('\n'.join(output)+'\n').encode()).hexdigest()}


def summarize(rows):
    summaries = []
    for motion in dict.fromkeys(r['motion_weight'] for r in rows):
        for variant in dict.fromkeys(r['variant'] for r in rows):
            selected = [r for r in rows if r['motion_weight'] == motion and r['variant'] == variant]
            counts = {k: sum(r[k] for r in selected) for k in COUNTS}
            denom = 2*counts['idtp']+counts['idfp']+counts['idfn']
            summaries.append({'motion_weight': motion, 'variant': variant, 'runs': len(selected),
                              **counts, 'idf1_mean': float(np.mean([r['idf1'] for r in selected])),
                              'idf1_pooled': 2*counts['idtp']/denom if denom else 0.,
                              'tracker_ms_mean': float(np.mean([r['tracker_ms_mean'] for r in selected])),
                              'mean_per_run_p95_ms': float(np.mean([r['tracker_ms_p95'] for r in selected]))})
    return summaries


def comparisons(rows):
    results = []
    for motion in dict.fromkeys(r['motion_weight'] for r in rows):
        baseline = {(r['scenario'], r['fps'], r['provenance'].get('seed')): r for r in rows
                    if r['motion_weight'] == motion and r['variant'] == 'off'}
        for variant in dict.fromkeys(r['variant'] for r in rows):
            if variant == 'off' or not baseline:
                continue
            pairs = [(baseline[(r['scenario'], r['fps'], r['provenance'].get('seed'))], r)
                     for r in rows if r['motion_weight'] == motion and r['variant'] == variant]
            results.append({'motion_weight': motion, 'variant': variant,
                'idf1_better_runs': sum(b['idf1'] > a['idf1']+1e-12 for a,b in pairs),
                'idf1_worse_runs': sum(b['idf1'] < a['idf1']-1e-12 for a,b in pairs),
                'identical_prediction_runs': sum(a['prediction_sha256'] == b['prediction_sha256'] for a,b in pairs),
                'same_id_return_delta': sum(b['same_id_returns']-a['same_id_returns'] for a,b in pairs),
                'wrong_reuse_delta': sum(b['wrong_reuses']-a['wrong_reuses'] for a,b in pairs)})
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--gt-root', type=Path)
    p.add_argument('--pd-dir', type=Path)
    p.add_argument('--camera', choices=('off', 'cached'), default='off')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--motion-weight', nargs='+', type=float, default=[0.])
    p.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument('--fps', nargs='+', type=float, default=[9.4, 18.25, 30.])
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--particle-seed', type=int, default=0)
    a = p.parse_args(argv)
    if a.seeds < 1 or a.seed_start < 0 or a.particle_seed < 0:
        p.error('seed count must be positive; seeds must be nonnegative')
    if any(not np.isfinite(x) or x <= 0 for x in a.fps):
        p.error('FPS must be finite and positive')
    if any(not np.isfinite(x) or x < 0 for x in a.motion_weight):
        p.error('motion weights must be finite and nonnegative')
    if bool(a.cache_dir) != bool(a.gt_root) or (a.pd_dir and not a.cache_dir):
        p.error('real replay requires both cache-dir and gt-root; pd-dir requires cache-dir')
    if (a.out/'results.json').exists():
        p.error('output results already exist; choose a fresh output directory')
    sequences = (real_sequences(a.cache_dir, a.gt_root, a.camera, a.pd_dir) if a.cache_dir else
                 [synthetic_sequence(s, fps, seed) for s in a.scenarios for fps in a.fps
                  for seed in range(a.seed_start, a.seed_start+a.seeds)])
    rows = []
    for motion in a.motion_weight:
        for index, sequence in enumerate(sequences):
            order = a.variants[index % len(a.variants):] + a.variants[:index % len(a.variants)]
            for variant in order:
                path = a.out/'predictions'/f'motion{motion:g}'/variant/f'{sequence.name}.txt' if a.cache_dir else None
                rows.append(run_sequence(sequence, variant, motion, a.particle_seed, path))
            if (index+1) % 15 == 0 or index == len(sequences)-1:
                print(f'motion={motion:g}: {index+1}/{len(sequences)} paired cases', flush=True)
    sources = ('src/primesol/cloud.py', 'src/primesol/cloud_term.py', 'src/primesol/skytrack.py',
               'scripts/bench_cloud_recovery.py', 'scripts/case2/case2_events.py')
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'hardware': hardware(),
              'legacy_reference': BASELINE_REF,
              'source_sha256': {s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
              'protocol': {'kind': 'real_cache' if a.cache_dir else 'synthetic',
                'motion_weights': a.motion_weight, 'variants': a.variants,
                'seed_start': a.seed_start, 'seeds': a.seeds, 'particle_seed': a.particle_seed,
                'fps': sorted(set(s.fps for s in sequences)), 'camera': a.camera if a.cache_dir else 'exact supplied transforms',
                'cost_budget': 1., 'seconds': None if a.cache_dir else 8,
                'synthetic_noise_px_per_axis': 3, 'synthetic_random_miss_rate': .05,
                'return_gap_seconds': .4, 'return_search_seconds': 1.,
                'scoring': 'MOT IoU >=0.5; GT-defined returns and one-to-one box matches',
                'timing': 'tracker.step plus PD setter; first 10 frames excluded; no detector, decode, scoring or I/O',
                'limitations': 'Synthetic noise draws are not real-video validation. Legacy real caches require caller provenance verification. New-target-near-exit is intentionally ambiguous without appearance.'},
              'summary': summarize(rows), 'comparisons_to_off': comparisons(rows),
              'by_scenario': {s: summarize([r for r in rows if r['scenario'] == s])
                              for s in dict.fromkeys(r['scenario'] for r in rows)}, 'runs': rows}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    lines = ['# Paired cloud recovery comparison', '',
             f"Hardware: {result['hardware']['cpu']}, {result['hardware']['system']} {result['hardware']['machine']}.",
             '', '| Motion | Variant | Mean IDF1 | Pooled IDF1 | Same-ID returns | Wrong reuses | Mean tracker ms |',
             '|---:|---|---:|---:|---:|---:|---:|']
    for r in result['summary']:
        lines.append(f"| {r['motion_weight']:g} | {r['variant']} | {r['idf1_mean']:.4f} | {r['idf1_pooled']:.4f} | {r['same_id_returns']}/{r['return_events']} | {r['wrong_reuses']} | {r['tracker_ms_mean']:.3f} |")
    lines += ['', result['protocol']['limitations'], '', 'See results.json for paired cases, hashes, regressions and timing scope.']
    (a.out/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return result


if __name__ == '__main__':
    main()
