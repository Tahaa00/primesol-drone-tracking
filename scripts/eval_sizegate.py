#!/usr/bin/env python3
"""Offline size-gate A/B; existing inputs only, all artifacts under --out.

Select each LOVO parameter on cal500 training videos by pooled IDF1, then returns,
then fewer switches, then declared variant order. Test videos never select it.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.skytrack import TrackerConfig
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences, load_mot
from case2.case2_events import find_reentries, match_frames, score_reentries
import eval_idlayer
from eval_oracle import hardware_name
from oracle_detections import generate

VARIANTS = {'off': {},
            'g03c5': dict(reentry_size_gate_mode='growing', reentry_gate_growth=.3, reentry_size_gate_max=5.),
            'g06c6': dict(reentry_size_gate_mode='growing', reentry_gate_growth=.6, reentry_size_gate_max=6.),
            'g10c6': dict(reentry_size_gate_mode='growing', reentry_gate_growth=1., reentry_size_gate_max=6.)}
CASES = [('cal500', 0), ('L0', 0), *[('L1', i) for i in range(5)],
         *[('L0+FPs-only', i) for i in range(5)]]


def pooled(sequences, folder):
    accumulators, names, returns, ids = [], [], [], 0
    for name, _, gt in sequences:
        pred = folder / (name + '.txt')
        accumulators.append(mot_accumulator(gt, pred))
        names.append(name)
        truth, hypothesis = load_mot(gt), load_mot(pred)
        events = score_reentries(find_reentries(truth), match_frames(truth, hypothesis))
        returns.extend(dict(video=name, **event) for event in events)
        ids += hypothesis.index.get_level_values('Id').nunique()
    metrics = score_sequences(accumulators, names)
    return dict(metrics=metrics['OVERALL'], videos={n: metrics[n] for n in names}, ids=int(ids),
                returns=sum(e['outcome'] == 'same_id' for e in returns), total=len(returns), events=returns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--videos', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--variant', choices=['prepare', 'original', *VARIANTS, 'lovo', 'timing'], required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seqs = discover_videos(args.videos)
    def cache(level, seed):
        return args.cache_dir if level == 'cal500' else args.out / 'caches' / level / str(seed)
    if args.variant == 'prepare':
        source = subprocess.check_output(['git', 'show', 'd7bdf47:src/primesol/skytrack.py'])
        (args.out / 'original_skytrack.py').write_bytes(source)
        provenance = dict(hardware=hardware_name(), dataset='reused practice data, not blind',
                          variants=VARIANTS, base='d7bdf47',
                          original_tracker_sha256=hashlib.sha256(source).hexdigest(), inputs={})
        for level, seed in CASES:
            for name, _, gt in seqs:
                template = args.cache_dir / (name + '.npz')
                provenance['inputs'][name] = {k: hashlib.sha256(v.read_bytes()).hexdigest()
                                              for k, v in [('gt', gt), ('cal500', template)]}
                if level != 'cal500':
                    generate(gt, template, cache(level, seed) / (name + '.npz'), level, seed)
        (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        print('Prepared 33 synthetic caches', flush=True)
        return
    if args.variant == 'timing':
        # Five paired passes, alternating order; tracker.step only, no scoring.
        timings = {v: [] for v in VARIANTS}
        for repeat in range(6):
            order = list(VARIANTS) if repeat % 2 else list(reversed(VARIANTS))
            for variant in order:
                durations = []
                for name, _, _ in seqs:
                    _, elapsed, _ = eval_idlayer.replay_cache(
                        args.cache_dir / (name + '.npz'), args.out / 'timing_prediction.txt',
                        TrackerConfig(**VARIANTS[variant]))
                    durations.extend(elapsed)
                if repeat:  # First complete pass is warmup.
                    timings[variant].append(sum(durations) / len(durations))
        (args.out / 'timing.json').write_text(json.dumps(timings, indent=2) + '\n')
        print(timings, flush=True)
        return
    if args.variant == 'lovo':
        folds = []
        for heldout in seqs:
            train = [s for s in seqs if s[0] != heldout[0]]
            scores = {v: pooled(train, args.out / v / 'cal500' / '0') for v in VARIANTS if v != 'off'}
            chosen = max(scores, key=lambda v: (scores[v]['metrics']['idf1'], scores[v]['returns'], -scores[v]['metrics']['num_switches']))
            tests = {}
            for level, seed in CASES:
                tests[f'{level}/{seed}'] = {v: pooled([heldout], args.out / v / level / str(seed)) for v in ['off', chosen]}
            folds.append(dict(heldout=heldout[0], chosen=chosen, training=scores, tests=tests))
        (args.out / 'lovo.json').write_text(json.dumps(folds, indent=2) + '\n')
        print([(f['heldout'], f['chosen']) for f in folds], flush=True)
        return
    production = eval_idlayer.SkyTracker
    if args.variant == 'original':
        spec = importlib.util.spec_from_file_location('primesol._sizegate_original', args.out / 'original_skytrack.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        eval_idlayer.SkyTracker = module.SkyTracker
        cfg = module.TrackerConfig()
    else:
        cfg = TrackerConfig(**VARIANTS[args.variant])
    rows = []
    for level, seed in CASES:
        folder = args.out / args.variant / level / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        durations = []
        for name, _, _ in seqs:
            _, elapsed, _ = eval_idlayer.replay_cache(cache(level, seed) / (name + '.npz'), folder / (name + '.txt'), cfg)
            durations.extend(elapsed)
            if args.variant == 'off':
                assert (folder / (name + '.txt')).read_bytes() == (args.out / 'original' / level / str(seed) / (name + '.txt')).read_bytes()
                if level == 'cal500':
                    assert replay_matches(prediction_path(args.cache_dir, name), (folder / (name + '.txt')).read_bytes())
        row = dict(level=level, seed=seed, **pooled(seqs, folder),
                   timing=dict(mean_ms=sum(durations)/len(durations), frames=len(durations)))
        rows.append(row)
        (args.out / (args.variant + '.json')).write_text(json.dumps(rows, indent=2) + '\n')
        print(args.variant, level, seed, row['metrics']['idf1'], row['returns'], flush=True)
    eval_idlayer.SkyTracker = production


if __name__ == '__main__':
    main()
