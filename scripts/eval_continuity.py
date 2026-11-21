"""Offline continuity A/B and LOVO on reused practice data, not blind.

Use existing oracle caches; every generated artifact lives beneath --out.
"""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from eval_idlayer import run
import eval_idlayer
from eval_oracle import count_returns, hardware_name, digest
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences
from primesol.skytrack import SkyTracker

VARIANTS = {'off': {'continuity': 'off'},
            'on': {'continuity': 'on', 'continuity_reuse_frames': 2, 'continuity_gate_growth': .5},
            'gentle': {'continuity': 'on', 'continuity_reuse_frames': 1, 'continuity_gate_growth': .25},
            'wide': {'continuity': 'on', 'continuity_reuse_frames': 3, 'continuity_gate_growth': 1.}}


def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = [('cal500', 0, args.cache_dir), ('L0', 0, args.oracle / 'L0/seed0/cache')]
    datasets += [(level, seed, args.oracle / level / f'seed{seed}/cache')
                 for level in ('L1', 'L0+FPs-only') for seed in range(5)]
    sequences = discover_videos(args.videos)
    spec = importlib.util.spec_from_file_location('primesol.continuity_frozen', args.before)
    frozen = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)
    records = []
    provenance = {'hardware': hardware_name(), 'data': 'reused practice data, not blind',
                  'before_sha256': digest(args.before), 'source_sha256': digest(Path('src/primesol/skytrack.py')),
                  'gt': {name: digest(gt) for name, _, gt in sequences},
                  'cache': {f'{level}/{seed}/{name}': digest(cache / f'{name}.npz')
                            for level, seed, cache in datasets for name, _, _ in sequences}}
    (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for label, overrides in VARIANTS.items():
        config = args.out / f'{label}.json'
        config.write_text(json.dumps(overrides) + '\n')
        for level, seed, cache in datasets:
            out = args.out / label / level / f'seed{seed}'
            options = SimpleNamespace(cache_dir=cache, videos=args.videos, out=out,
                                      config=config, no_gt=False, camera_correction='off')
            with redirect_stdout(io.StringIO()):
                run(options)
            results = json.loads((out / 'results.json').read_text())
            returns = count_returns(args.videos, out)
            if label == 'off' and level in {'cal500', 'L0'}:
                expected = (.800330, 9, 12, 4) if level == 'cal500' else (.867744, 7, 10, 6)
                overall = results['overall']
                assert abs(overall['metrics']['idf1'] - expected[0]) < 1e-6
                assert (overall['metrics']['num_switches'], overall['predicted_ids'], returns['same_id']) == expected[1:]
                assert returns['total'] == 11
            records.append(dict(variant=label, level=level, seed=seed, results=results, returns=returns))
            if label == 'off':
                eval_idlayer.SkyTracker = frozen.SkyTracker
                try:
                    reference = args.out / 'frozen' / level / f'seed{seed}'
                    options.out = reference
                    with redirect_stdout(io.StringIO()):
                        run(options)
                    for name, _, _ in sequences:
                        assert (out / f'{name}.txt').read_bytes() == (reference / f'{name}.txt').read_bytes()
                finally:
                    eval_idlayer.SkyTracker = SkyTracker
            (args.out / 'scores.json').write_text(json.dumps(records, indent=2) + '\n')
            print(label, level, seed, results['overall']['metrics']['idf1'], returns['same_id'], flush=True)
    # Select solely on cal500 pooled training IDF1, then returns, switches, declared order.
    folds = []
    for held, _, held_gt in sequences:
        train = [(name, gt) for name, _, gt in sequences if name != held]
        candidates = []
        for label in VARIANTS:
            if label == 'off':
                continue
            folder = args.out / label / 'cal500/seed0'
            score = score_sequences([mot_accumulator(gt, folder / f'{name}.txt') for name, gt in train],
                                    [name for name, _ in train])['OVERALL']
            events = next(r for r in records if r['variant'] == label and r['level'] == 'cal500')['returns']['events']
            ret = sum(e['video'] != held and e['outcome'] == 'same_id' for e in events)
            candidates.append((score['idf1'], ret, -score['num_switches'], label))
        best = max(candidates, key=lambda c: c[:3])[-1]
        def held_result(label):
            r = next(r for r in records if r['variant'] == label and r['level'] == 'cal500')
            row = next(v for v in r['results']['videos'] if v['video'] == held)
            ev = [e for e in r['returns']['events'] if e['video'] == held]
            return dict(idf1=row['metrics']['idf1'], idsw=row['metrics']['num_switches'],
                        ids=row['predicted_ids'], returns=sum(e['outcome'] == 'same_id' for e in ev), total=len(ev))
        folds.append(dict(held=held, selected=best, off=held_result('off'), on=held_result(best), training=candidates))
    (args.out / 'lovo.json').write_text(json.dumps(folds, indent=2) + '\n')
    lines = [f"Hardware: {provenance['hardware']}. All numbers: reused practice data, not blind.",
             'Mean [min–max] across seeds 0–4; pooled per seed. Returns denominator 11.',
             '| Variant | Dataset | IDF1 | IDSW | IDs | Returns /11 | tracker ms/frame |',
             '|---|---|---:|---:|---:|---:|---:|']
    for label in VARIANTS:
        for level in ('cal500', 'L0', 'L1', 'L0+FPs-only'):
            rows = [r for r in records if r['variant'] == label and r['level'] == level]
            values = [[r['results']['overall']['metrics']['idf1'], r['results']['overall']['metrics']['num_switches'],
                       r['results']['overall']['predicted_ids'], r['returns']['same_id'],
                       r['results']['overall']['tracker']['mean_ms']] for r in rows]
            def fmt(v, d):
                return f'{np.mean(v):.{d}f}' + (f' [{min(v):.{d}f}–{max(v):.{d}f}]' if len(v) > 1 else '')
            cells = [fmt(v, d) for v, d in zip(np.array(values).T, (6, 1, 1, 1, 3))]
            lines.append('| ' + ' | '.join([label, level, *cells]) + ' |')
    lines += ['LOVO: select free parameters using only two cal500 videos; score third. Easy and medium are the same recording, so folds are not independent.']
    for f in folds:
        lines.append(f"{f['held']}: {f['selected']}; OFF {f['off']}; selected ON {f['on']}.")
    lines += ['Timing is tracker.step only; excludes detector, I/O, writing and stabilization. End-to-end FPS and mAP@50 not measured.',
              'OFF vs pre-change source: all 36 requested cache/video MOT outputs byte-identical.']
    (args.out / 'report.md').write_text('\n\n'.join(lines[:2]) + '\n\n' + '\n'.join(lines[2:]) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache-dir', 'oracle', 'videos', 'out', 'before'):
        p.add_argument('--' + arg, type=Path, required=True)
    evaluate(p.parse_args())
