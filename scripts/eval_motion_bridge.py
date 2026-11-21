"""Offline eight-configuration diagnosis grid and conservative LOVO selection.

Choose on pooled training IDF1 subject to no training-clip IDF1 regression.
Ties prefer the earlier/simpler config (baseline first). Held-out GT is never
used in selection. Reused practice clips do not establish blind generalization.
"""
import argparse
from dataclasses import asdict
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from eval_idlayer import replay_cache
from primesol.skytrack import TrackerConfig
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences


def configurations():
    # A score pedestal f is equivalent to translating all three decision gates
    # by f + (1-f)*gate. MOT has no score column; no cache is modified.
    rows = [('baseline', {})]
    for floor in [.1, .16, .2, .24, .3]:
        rows.append((f'floor_{floor:g}', dict(hi=.5+.5*floor, birth=.5+.5*floor, lo=.05+.95*floor)))
    rows.extend([('global_speed48', dict(max_speed_boxes_s=48)),
                 ('motion_bridge', dict(reentry_motion_bridge=True))])
    return rows


def select_training(rows, training):
    baseline = rows[0]
    eligible = [r for r in rows if all(r['scores'][n]['idf1'] >= baseline['scores'][n]['idf1'] - 1e-12
                                     for n in training)]
    key = 'ALL' if len(training) == len(baseline['scores'])-1 else next(
        n for n in baseline['scores'] if n != 'OVERALL' and n not in training)
    return max(eligible, key=lambda r: r['training'][key]['idf1'])



def extra_sanity(cache_dir, out, calibration=None, hef=None):
    """Report IDs and contiguous-output track segments; never mutate caches."""
    from eval_idlayer import load_cache
    source = Path(cache_dir)
    if calibration:
        from primesol.hailo_detect import ScoreCalibration
        remap = ScoreCalibration(calibration, hef)
        source = out / 'extra_remapped'
        source.mkdir(exist_ok=True)
        for path in sorted(Path(cache_dir).glob('*.npz')):
            data = load_cache(path)
            data['scores'] = remap(data['scores']).astype(np.float32)
            np.savez(source / path.name, **data)
    if not list(source.glob('*.npz')):
        raise ValueError('No extra caches found')
    result = {}
    for label, cfg in [('baseline', TrackerConfig()),
                       ('motion_bridge', TrackerConfig(reentry_motion_bridge=True))]:
        dest = out / f'extra_{label}'
        dest.mkdir(exist_ok=True)
        rows = []
        for path in sorted(source.glob('*.npz')):
            pred = dest / f'{path.stem}.txt'
            row, _, _ = replay_cache(path, pred, cfg)
            mot = np.loadtxt(pred, delimiter=',', ndmin=2) if pred.stat().st_size else np.empty((0,6))
            ids = np.unique(mot[:,1])
            segments = sum(1 + int((np.diff(mot[mot[:,1] == hid,0]) > 1).sum()) for hid in ids)
            row.update(segments=segments, rows=len(mot),
                       mean_id_length=len(mot)/len(ids) if len(ids) else 0.,
                       mean_segment_length=len(mot)/segments if segments else 0.)
            rows.append(row)
        result[label] = rows
    (out / 'extra_sanity.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--videos', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--baseline-pred', help='Frozen Fara or legacy predictions for track parity')
    p.add_argument('--extra-cache-dir', help='Optional unlabelled detection caches')
    p.add_argument('--score-calibration', help='Remap RAW extra caches into output directory')
    p.add_argument('--hef', help='HEF used to verify calibration provenance')
    args = p.parse_args()
    if bool(args.score_calibration) != bool(args.hef):
        p.error('--score-calibration and --hef must be supplied together')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    seq = discover_videos(args.videos)
    names = [s[0] for s in seq]
    rows, accumulators_by_label = [], {}
    for label, overrides in configurations():
        cfg = TrackerConfig(**overrides)
        dest = out / label; dest.mkdir(exist_ok=True)
        accumulators, timings = [], []
        for name, _, gt in seq:
            pred = dest / f'{name}.txt'
            timing, _, _ = replay_cache(Path(args.cache_dir) / f'{name}.npz', pred, cfg)
            timings.append(timing)
            if label == 'baseline' and args.baseline_pred:
                assert replay_matches(prediction_path(args.baseline_pred, name), pred.read_bytes()), name
            accumulators.append(mot_accumulator(gt, pred))
        scores = score_sequences(accumulators, names)
        training = {held: score_sequences([a for a,n in zip(accumulators,names) if n != held],
                                          [n for n in names if n != held])['OVERALL'] for held in names}
        training['ALL'] = scores['OVERALL']
        row = dict(label=label, overrides=overrides, config=asdict(cfg), scores=scores, training=training, timing=timings)
        rows.append(row); accumulators_by_label[label] = dict(zip(names,accumulators))
        print(label, 'pooled', round(scores['OVERALL']['idf1'],6),
              'clips', [round(scores[n]['idf1'],6) for n in names], flush=True)
        (out / 'grid.json').write_text(json.dumps(rows, indent=2) + '\n')
    selected = select_training(rows, names)
    folds, held_acc = {}, []
    for held in names:
        row = select_training(rows, [n for n in names if n != held])
        folds[held] = dict(label=row['label'], config=row['overrides'],
                           training_idf1=row['training'][held]['idf1'], held_out=row['scores'][held])
        held_acc.append(accumulators_by_label[row['label']][held])
    result = dict(best=selected['label'], best_config=selected['overrides'], folds=folds,
                  pooled_lovo=score_sequences(held_acc,names)['OVERALL'])
    (out / 'lovo.json').write_text(json.dumps(result, indent=2) + '\n')
    print('selection', json.dumps(result), flush=True)
    if args.extra_cache_dir:
        extra_sanity(args.extra_cache_dir, out, args.score_calibration, args.hef)


if __name__ == '__main__':
    main()
