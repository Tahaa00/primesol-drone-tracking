#!/usr/bin/env python3
"""Reproducible oracle study; outputs stay external, production defaults untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
from types import SimpleNamespace

import numpy as np

from oracle_detections import generate, LEVELS
from eval_idlayer import load_cache, run
from diagnose_reentries import diagnose, DiagnosticTracker
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, load_mot, mot_accumulator
from case2.case2_events import find_reentries, match_frames, score_reentries


class AssignmentTrace(DiagnosticTracker):
    """Read-only evidence of actual active/tentative matching, including gates."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.assignments = []

    def _match(self, tracks, indices, centres, sizes):
        result = super()._match(tracks, indices, centres, sizes)
        if tracks and len(indices):
            options = []
            for track in tracks:
                for index in indices:
                    variance = np.diag(track.P)[:2] + max(self.cfg.min_noise_px, self.cfg.measurement_noise_boxes * max(sizes[index])) ** 2
                    distance = float(np.sqrt(np.sum((track.x[:2] - centres[index]) ** 2 / variance)))
                    ratios = np.abs(np.log(sizes[index] / track.size))
                    options.append(dict(id=track.id, status=track.status, detection=int(index),
                                        distance=distance, match_gate=self.cfg.match_gate,
                                        size_ratio=float(np.exp(ratios.max())), size_ratio_gate=self.cfg.size_ratio_gate,
                                        cost=float(distance + self.cfg.match_size_weight * ratios.sum()),
                                        selected=any(t is track and i == index for t, i in result[0])))
            self.assignments.append(dict(frame=self.frame, options=options))
        return result


def switch_evidence(cache, gt, pred, out):
    data = load_cache(cache)
    trace = AssignmentTrace(float(data['fps']), int(data['width']), int(data['height']))
    emitted = []
    for f in data['frames']:
        mask = data['frame_index'] == f
        dets = np.column_stack((data['boxes'][mask], data['scores'][mask]))
        for t in trace.step(dets, np.eye(3)[:2], False):
            line = t.to_mot(int(data['width']), int(data['height']))
            if line:
                emitted.append(line + '\n')
    assert replay_matches(pred, ''.join(emitted).encode()), 'Assignment instrumentation changed MOT'
    acc = mot_accumulator(gt, pred)
    prior = {}
    rows = []
    for (frame, _), event in acc.events.iterrows():
        if event.Type not in ('MATCH', 'SWITCH'):
            continue
        identity, hyp = int(event.OId), int(event.HId)
        if event.Type == 'SWITCH':
            previous = prior.get(identity)
            confirmation = next((c for c in reversed(trace.confirmations) if c['frame'] <= frame and c['assigned_id'] == hyp), None)
            rows.append(dict(frame=int(frame), gt_id=identity, previous=previous, new_id=hyp,
                             confirmation=confirmation,
                             assignments=[a for a in trace.assignments if a['frame'] == frame]))
        prior[identity] = dict(frame=int(frame), id=hyp)
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    return rows


def count_returns(videos, predictions):
    rows = []
    for name, _, gt in discover_videos(videos):
        truth = load_mot(gt)
        events = score_reentries(find_reentries(truth), match_frames(truth, load_mot(prediction_path(predictions, name))))
        rows.extend(dict(video=name, **event) for event in events)
    return dict(same_id=sum(r['outcome'] == 'same_id' for r in rows), total=len(rows), events=rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware_name():
    chip = platform.processor() or platform.machine()
    if platform.system() == 'Darwin':
        try:
            info = json.loads(subprocess.check_output(['system_profiler', 'SPHardwareDataType', '-json']))
            chip = info['SPHardwareDataType'][0].get('chip_type', chip)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
            pass
    return f'{chip} CPU, {platform.system()} {platform.machine()}'


def study(args):
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = args.out / 'baseline'
    baseline.mkdir(exist_ok=True)
    _, overall = run(SimpleNamespace(cache_dir=args.cache_dir, videos=args.videos, out=baseline,
                                     config=None, no_gt=False, camera_correction='off'))
    returns = count_returns(args.videos, baseline)
    assert abs(overall['metrics']['idf1'] - .800330) < .000001 and overall['metrics']['num_switches'] == 9 and overall['predicted_ids'] == 12 and returns['same_id'] == 4 and returns['total'] == 11, 'Baseline gate failed; STOP'
    diagnose(args.cache_dir, args.videos, baseline, baseline / 'diagnosis.csv', baseline / 'diagnosis_evidence.json')
    sequences = discover_videos(args.videos)
    summary = [dict(level='cal500 baseline', seed=None, results=json.loads((baseline / 'results.json').read_text()), returns=returns)]
    provenance = dict(base='1b6432f', hardware=hardware_name(), python=platform.python_version(),
                      dataset='reused practice data, not blind',
                      caches={name: digest(args.cache_dir / (name + '.npz')) for name, _, _ in sequences},
                      gt={name: digest(gt) for name, _, gt in sequences})
    (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for level in LEVELS:
        for seed in range(1 if level == 'L0' else 5):
            folder = args.out / level / f'seed{seed}'
            caches, predictions = folder / 'cache', folder / 'pred'
            predictions.mkdir(parents=True, exist_ok=True)
            stats = {}
            for name, _, gt in sequences:
                stats[name] = generate(gt, args.cache_dir / (name + '.npz'), caches / (name + '.npz'), level, seed)
            (folder / 'generation.json').write_text(json.dumps(stats, indent=2) + '\n')
            run(SimpleNamespace(cache_dir=caches, videos=args.videos, out=predictions, config=None, no_gt=False, camera_correction='off'))
            returns = count_returns(args.videos, predictions)
            summary.append(dict(level=level, seed=seed, generation=stats,
                                results=json.loads((predictions / 'results.json').read_text()), returns=returns))
            if level == 'L0' or (level == 'L1' and seed == 0):
                diagnose(caches, args.videos, predictions, folder / 'diagnosis.csv', folder / 'diagnosis_evidence.json')
                for name, _, gt in sequences:
                    switch_evidence(caches / (name + '.npz'), gt, predictions / (name + '.txt'), folder / (name + '_switches.json'))
            (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for name, _, gt in sequences:
        switch_evidence(args.cache_dir / (name + '.npz'), gt, baseline / (name + '.txt'), baseline / (name + '_switches.json'))
    return summary


def metric_table(summary):
    lines = ['| Level | Pooled IDF1 | MOTA | IDSW | IDs (GT 6) | DetF1 | Same-ID /11 | Easy IDF1 | Medium IDF1 | Hard IDF1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for level in ['cal500 baseline', *LEVELS]:
        rows = [r for r in summary if r['level'] == level]
        def fmt(values, digits=3):
            if len(values) == 1:
                return f'{values[0]:.{digits}f}'
            return f'{np.mean(values):.{digits}f} [{min(values):.{digits}f}–{max(values):.{digits}f}]'
        cells = [level]
        for key in ('idf1', 'mota', 'num_switches'):
            cells.append(fmt([r['results']['overall']['metrics'][key] for r in rows], 1 if key == 'num_switches' else 3))
        cells.append(fmt([r['results']['overall']['predicted_ids'] for r in rows], 1))
        cells.append(fmt([r['results']['overall']['metrics']['detection_f1'] for r in rows]))
        cells.append(fmt([r['returns']['same_id'] for r in rows], 1))
        for name in ('easy', 'medium', 'hard'):
            cells.append(fmt([next(v['metrics']['idf1'] for v in r['results']['videos'] if v['video'].endswith(name)) for r in rows]))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def write_report(out):
    import csv
    summary = json.loads((out / 'summary.json').read_text())
    hardware = json.loads((out / 'provenance.json').read_text())['hardware']
    text = ['# Oracle detector ceiling',
            f'**All measurements: reused practice data, not blind. Hardware: {hardware}.**',
            'Frozen base `1b6432f`; camera correction OFF, CNN OFF, cloud OFF, motion weight 0, backfill OFF. No tracker configuration or src changes. '
            'Existing environment reused; no installs, training, Pi access or new datasets/models. '
            'GT identifiers are used internally only to keep miss bursts on a continuous trajectory; caches contain boxes and scores only, never GT identities.',
            '## Results — reused practice data, not blind',
            'Baseline reproduced before generation: IDF1 0.800330, MOTA 0.749374, nine IDSW, twelve IDs, four of eleven same-ID returns. '
            'Each noisy row is the arithmetic mean [min–max] across seeds 0–4; pooling is across videos within each seed, not a mean of per-video IDF1. '
            'Same-ID counts are x/11 per run; their means may be fractional. GT identities are sequence-local (two per video). '
            'DetF1 scores emitted tracker boxes at IoU 0.5; it is not raw oracle recall.',
            metric_table(summary),
            'L0 is the measured perfect-box ceiling on these clips, not a theoretical upper bound over every possible detector. '
            'L1 seed 0: pooled IDF1 0.846232, MOTA 0.921001, seven switches, ten IDs, DetF1 0.959931 and 6/11 returns. '
            'L1 seed 1 falls to 0.471949 IDF1 despite DetF1 0.960093: seed sensitivity matters more than a single favorable run.',
            'The paired single-factor means fall from L0 IDF1 0.867744 to misses-only 0.749235 (−0.118509) and FPs-only 0.627850 (−0.239895). '
            'Persistent synthetic branch FPs hurt more under this specified model; this does not establish their frequency in deployment.',
            '## Generation audit — reused practice data, not blind',
            'L1/L2/L3 retain approximately 95%/90%/85% of GT annotations. Independent random singles consume 2%; additional misses are contiguous per-drone bursts, '
            'stopping at GT visibility gaps. Border/small-box burst starts have 3x sampling weight (within 5% of frame edge, or either side <20 px). '
            'L1 lengths 3–15; L2 lengths 3–20 interior / 3–30 risky; L3 lengths 3–30 with more bursts. '
            'A remaining budget shorter than three boxes is left intact. These are targets, not fitted tracker parameters.',
            'Gaussian standard deviations are 3% of width/height for centre and 5% for size; L3 doubles both. '
            'Main noisy levels use uniform 0.50–0.95 scores; L2/L3 replace exactly rounded 10%/15% of retained TPs with uniform 0.10–0.30 scores. '
            'Random FP event counts are Poisson at 2/5/10 per source-video minute, lasting 1–5/1–10/1–10 frames. '
            'FP sizes are sampled from GT sizes, capped at a third of the image. L2/L3 use two/three fixed lower-half branch boxes each, '
            'with 1% positional jitter, 10–60-frame sampled visibility intervals and approximately 30% occupancy per branch. '
            'FP scores are uniform 0.50–0.95. Intervals can overlap/merge. All jittered boxes are clipped to the image.',
            'The ablations share the exact L2 miss/FP random streams for the same seed and video; other factors remain L0. '
            'NPZs preserve frames, T, blind, stab_ms, width, height, fps and n_frames from the corresponding cal500 cache. '
            'Raw GT xywh becomes xyxy without a coordinate shift, matching Track.to_mot; evaluation subtracts one from both GT and predictions. '
            'No GT boxes in these clips extend outside the image. Five-seed ranges are descriptive, not confidence intervals.',
            '| Level | Achieved TP retention mean [min–max] | Injected FP boxes mean [min–max] |',
            '|---|---:|---:|']
    for level in LEVELS:
        rows = [r for r in summary if r['level'] == level]
        recalls = [sum(v['retained_tp'] for v in r['generation'].values()) / sum(v['gt_boxes'] for v in r['generation'].values()) for r in rows]
        fps = [sum(v['fp_boxes'] for v in r['generation'].values()) for r in rows]
        text.append(f'| {level} | {np.mean(recalls):.6f} [{min(recalls):.6f}–{max(recalls):.6f}] | {np.mean(fps):.1f} [{min(fps)}–{max(fps)}] |')
    for level in ('L0', 'L1'):
        folder = out / level / 'seed0'
        diagnosis = list(csv.DictReader((folder / 'diagnosis.csv').open()))
        text += [f'## {level} seed 0: every ID switch — reused practice data, not blind',
                 'SWITCH events use the unchanged motmetrics accumulator (IoU 0.5). '
                 'Assignment costs below are the actual active/tentative Mahalanobis-plus-size costs; return costs are separate joint-confirmation costs. '
                 'The diagnostic subclass calls the original methods and asserts byte-identical MOT output.',
                 '| Video | Frame | GT ID | Old→new ID | Evidence / tracker cause |', '|---|---:|---:|---|---|']
        for path in sorted(folder.glob('*_switches.json')):
            name = path.name.removesuffix('_switches.json')
            for row in json.loads(path.read_text()):
                old, new, frame = row['previous']['id'], row['new_id'], row['frame']
                event = next((e for e in diagnosis if e['video'] == name and int(e['gt_id']) == row['gt_id'] and e['first_matched_return_frame'] == str(frame) and e['outcome'] != 'same_id'), None)
                if event:
                    cause = event['cause']
                else:
                    options = row['assignments'][-1]['options']
                    selected = next((o for o in options if o['selected'] and o['id'] == new), None)
                    if selected is None:
                        selected = next(o for o in options if o['selected'] and o['id'] is None)
                    prior = next((o for o in options if o['id'] == old and o['detection'] == selected['detection']), None)
                    cause = f"chosen {'tentative' if selected['id'] is None else 'active ID '+str(new)} cost {selected['cost']:.6f}"
                    if prior:
                        cause += (f"; old ID distance {prior['distance']:.6f} / gate {prior['match_gate']}, size ratio {prior['size_ratio']:.6f} / gate {prior['size_ratio_gate']}, cost {prior['cost']:.6f}")
                        cause += '; old ID gated out' if prior['distance'] > prior['match_gate'] or prior['size_ratio'] > prior['size_ratio_gate'] else '; lower-cost competing active/tentative assignment'
                    confirmation = row['confirmation']
                    if confirmation and confirmation['frame'] == frame:
                        active = next((s for s in confirmation['available'] if s['id'] == old), None)
                        if active:
                            cause += f"; old ID still {active['status']} (last seen {active['last_seen_frame']}), excluded from lost-ID reuse"
                        for option in confirmation['lost_options']:
                            cause += f"; lost ID {option['id']}: {option['reason']}, cost {option['cost']} / threshold {option['threshold']:.4f}"
                text.append(f"| {name.split('_')[-1]} | {frame} | {row['gt_id']} | {old}→{new} | {cause} |")
        text += [f'## {level} seed 0: every failed return — reused practice data, not blind',
                 '| Video | Exit→return frame | GT ID | Outcome | diagnose_reentries cause |', '|---|---|---:|---|---|']
        for event in diagnosis:
            if event['outcome'] != 'same_id':
                text.append(f"| {event['video'].split('_')[-1]} | {event['exit_frame']}→{event['return_frame']} | {event['gt_id']} | {event['outcome']} | {event['cause']} |")
        text.append('For no-pre-exit-ID events no reuse cost/gate was evaluated: the three-frame (986–988) and one-frame (1314) GT appearances '
                    'are shorter than confirm_s=0.10 at 30 FPS (four observations spanning three intervals). '
                    'Both L0 and L1 have all those high-score pre-exit boxes. Hard GT1 return 25→75 restores its earlier true ID1 yet fails '
                    'the scorer’s immediate pre-exit ID2 anchor: this is fragmentation, not necessarily assignment to a different physical drone.')
    text += ['## Baseline failures removed or changed — reused practice data, not blind',
             'Same-ID recovery in BOTH L0 and L1 seed 0 removes these baseline failures (detector-associated under this controlled replacement):',
             '- Hard GT2 649→678: baseline has no pre-exit detection (best IoU 0); oracle confirms before exit and reuses the ID.',
             '- Hard GT1 1031→1087: baseline chooses competing lost ID5 (cost 1.879645 vs anchor 2.150110); oracle removes that false-identity history and returns the anchor.',
             '- Hard GT1 1130→1148: baseline chooses ID1 (0.586503 vs anchor ID5 0.595506); oracle preserves the immediate anchor. Baseline restores an earlier true identity, so the return improvement is scorer-dependent.',
             'Baseline SWITCH events absent in both oracle runs: medium GT1 frame 594 and hard GT2 frame 813, GT1 frames 1091 and 1155, GT2 frames 1020 and 1346. '
             'The first four are detector-associated improvements (the latter two GT1 cases are the return events above). '
             'Do not call the other two solved: hard GT2 switches at 1023 instead of 1020, and 1346 loses its switch event while the 1314→1341 return still has no pre-exit anchor. '
             'Easy GT2 frame 206 and return switch 437 persist; baseline frame 243 persists at L0 but becomes frame 208 at L1 seed 0.',
             'Baseline detector misses at hard GT2 986–988 and 1314 disappear, but their failed returns persist because confirmation needs a longer observation span. '
             'Baseline missed return 848→928 gains an oracle track but still fails same-ID via the size gate. '
             'New oracle failures include hard GT1 frames 19 and 78; raw high-quality detections expose early fragmentation hidden by baseline misses.',
             '## Suspected source roots (seven lines; no fixes)',
             '- Easy GT2 switch 206 (L0/L1): `src/primesol/skytrack.py:329` / `:358` lower-cost tentative competes with still-active ID2; `match_gate=3.5`, `match_size_weight=0.6`, no identity continuity preference.',
             '- Easy GT2 switch 243 (L0) / 208 (L1): `src/primesol/skytrack.py:359` picks cheaper tentative/active competitor; `:475` excludes active anchor from reuse (`active_miss_s=0.20`).',
             '- Easy GT2 return 434 / switch 437 (both): `src/primesol/skytrack.py:383` rejects size ratio >3 (`size_ratio_gate=3`, `reentry_gate_growth=0`); `:488` chooses another eligible lost ID.',
             '- Hard GT1 switch 19 (both): `src/primesol/skytrack.py:341` old ID outside `match_gate=3.5`; `:475` cannot reuse it while active, tentative confirms with `confirm_s=0.10`.',
             '- Hard GT1 return 75 / switch 78 (both): `src/primesol/skytrack.py:394` / `:488` motion/size cost favors earlier ID1 over immediate anchor ID2 (`motion_weight=0.3`, `reuse_margin=0.4`); earlier fragmentation is causal.',
             '- Hard GT2 return 928 / switch 931 and switch 1023 (both): `src/primesol/skytrack.py:383` size gate >3 at return; `:341` Mahalanobis gate >3.5 later, while `:475` excludes still-active ID4.',
             '- Hard GT2 returns 1015 and 1341 (both): `src/primesol/skytrack.py:642` requires `confirm_s=0.10`; pre-exit visible spans <0.10s. `:675` emits active only; `backfill=False`, `low_revive_score=0`.',
             '## Evidence and reproduction',
             'All study measurements above are reused practice data, not blind. Source cache/GT SHA256 and hardware are in `provenance.json`; '
             '`summary.json` holds every seed, per-video metric and all return events. Each run has `generation.json`, cache NPZs and six-column MOT predictions. '
             'L0/L1 seed 0 and baseline include `diagnosis.csv`, `diagnosis_evidence.json` and `*_switches.json`. '
             'No end-to-end FPS or detector mAP was measured. Replay latency is not a deployment throughput benchmark.',
             '```sh\npython scripts/eval_oracle.py --cache-dir "$CAL500_CACHE" --videos "$PRACTICE_ROOT" --out "$ORACLE_OUT"\npython -m pytest -q\n```',
             'No new external library, model or dataset was added. This uses existing supplied practice annotations and installed project dependencies. '
             'No research or license claims were introduced.']
    rendered = re.sub(r'(?<=\|)\n\n(?=\|)', '\n', '\n\n'.join(text))
    (out / 'report.md').write_text(rendered + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True, type=Path)
    p.add_argument('--videos', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    study(args)
    write_report(args.out)


if __name__ == '__main__':
    main()
