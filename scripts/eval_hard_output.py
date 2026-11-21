"""Evaluate output confirmation; optionally include prior exploratory grids in LOVO.

Selection maximizes pooled training IDF1 with no training IDF1/MOTA regression.
Exploratory JSONs are measured evidence, not configurations replayed by this file.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from eval_idlayer import replay_cache
from primesol.skytrack import TrackerConfig
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences


def select_training(rows, training):
    """Maximize pooled IDF1; reject any training IDF1 or MOTA regression.

    Held-out scores never enter eligibility or ranking. Ties keep the first
    configuration (baseline first).
    """
    baseline = rows[0]
    eligible = [r for r in rows if all(
        r['scores'][n][metric] >= baseline['scores'][n][metric] - 1e-12
        for n in training for metric in ('idf1', 'mota'))]
    key = 'ALL' if len(training) == len(baseline['scores'])-1 else next(
        n for n in baseline['scores'] if n != 'OVERALL' and n not in training)
    return max(eligible, key=lambda r: r['training'][key]['idf1'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--videos', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--diagnostic-grid', action='append', default=[],
                   help='Prior measured grid.json; skip its duplicate baseline row')
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sequences = discover_videos(args.videos)
    names = [n for n, _, _ in sequences]
    rows, accs = [], {}
    for duration in [0., .75]:
        label = f'support_{duration:g}'
        overrides = dict(reentry_motion_bridge=True, output_min_support_s=duration)
        dest = out / label; dest.mkdir(exist_ok=True)
        accumulators, timing = [], []
        for name, _, gt in sequences:
            pred = dest / f'{name}.txt'
            stats, _, _ = replay_cache(Path(args.cache_dir) / f'{name}.npz', pred, TrackerConfig(**overrides))
            timing.append(stats)
            accumulators.append(mot_accumulator(gt, pred))
        scores = score_sequences(accumulators, names)
        training = {held: score_sequences([a for a,n in zip(accumulators,names) if n != held],
                    [n for n in names if n != held])['OVERALL'] for held in names}
        training['ALL'] = scores['OVERALL']
        row = dict(label=label, overrides=overrides, scores=scores, training=training, timing=timing)
        rows.append(row); accs[label] = dict(zip(names, accumulators))
        print(label, {n: round(s['idf1'], 6) for n,s in scores.items()}, flush=True)
        (out / 'grid.json').write_text(json.dumps(rows, indent=2) + '\n')
    for grid in args.diagnostic_grid:
        prior = json.loads(Path(grid).read_text())
        rows.extend(prior[1:])
        for row in prior[1:]:
            dest = Path(grid).parent / row['label']
            accs[row['label']] = {name: mot_accumulator(gt, dest / f'{name}.txt')
                                 for name, _, gt in sequences}
    if len(rows) > 12:
        raise ValueError('At most 12 total configurations are allowed')
    (out / 'grid.json').write_text(json.dumps(rows, indent=2) + '\n')
    best = select_training(rows, names)
    folds, selected = {}, []
    for held in names:
        row = select_training(rows, [n for n in names if n != held])
        folds[held] = dict(label=row['label'], held_out=row['scores'][held])
        selected.append(accs[row['label']][held])
    result = dict(best=best['label'], config=best['overrides'], folds=folds,
                  pooled_lovo=score_sequences(selected,names)['OVERALL'])
    (out / 'lovo.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
