"""Offline combined flag study; all evidence stays in the supplied output directory.

No detector runs. Select combined candidates on two cal500 clips only, by pooled
IDF1, returns, fewer switches, then declaration order; score the held-out third.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src')]
import numpy as np
import eval_idlayer
from eval_sizegate import pooled
from eval_oracle import hardware_name
from primesol.skytrack import TrackerConfig
from primesol.mot_io import prediction_path, replay_matches
from primesol.evaluation import discover_videos, mot_accumulator

SIZE = dict(reentry_size_gate_mode='growing', reentry_gate_growth=.3, reentry_size_gate_max=5.)
CONT = dict(continuity='on', continuity_reuse_frames=2, continuity_gate_growth=.5)
BIRTH = dict(birth_guard='on', birth_guard_motion_boxes=.1)
VARIANTS = {'off': {}, 'size': SIZE, 'continuity': CONT, 'birth': BIRTH,
            'continuity+birth': dict(**CONT, **BIRTH), 'all': dict(**SIZE, **CONT, **BIRTH)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('cal', 'oracle', 'videos', 'extra', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seqs = discover_videos(a.videos)
    datasets = [('cal500', 0, a.cal), ('L0', 0, a.oracle / 'L0/seed0/cache')]
    datasets += [(level, seed, a.oracle / level / f'seed{seed}/cache')
                 for level in ('L1', 'L0+FPs-only') for seed in range(5)]
    source = subprocess.check_output(['git', 'show', 'd7bdf47:src/primesol/skytrack.py'])
    frozen_path = a.out / 'frozen_skytrack.py'
    frozen_path.write_bytes(source)
    spec = importlib.util.spec_from_file_location('primesol.combined_frozen', frozen_path)
    frozen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)
    original = eval_idlayer.SkyTracker
    # Protect positional callers: every original field stays at its old index.
    assert list(TrackerConfig.__dataclass_fields__)[:len(frozen.TrackerConfig.__dataclass_fields__)] == list(frozen.TrackerConfig.__dataclass_fields__)
    provenance = dict(hardware=hardware_name(), data='reused practice data, not blind', base='d7bdf47',
                      frozen_sha256=hashlib.sha256(source).hexdigest(),
                      source_sha256=hashlib.sha256(Path('src/primesol/skytrack.py').read_bytes()).hexdigest(),
                      variants=VARIANTS, inputs={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for _, _, caches in datasets for name, _, gt in seqs for path in (caches / f'{name}.npz', gt)})
    (a.out / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    rows, byte_checks = [], []
    def evaluate(label, params, level, seed, caches):
        folder = a.out / label / level / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        timings = []
        for name, _, _ in seqs:
            pred = folder / f'{name}.txt'
            _, durations, _ = eval_idlayer.replay_cache(caches / f'{name}.npz', pred, TrackerConfig(**params))
            timings.extend(durations)
            if label == 'off':
                eval_idlayer.SkyTracker = frozen.SkyTracker
                try:
                    ref = folder / f'{name}.frozen.txt'
                    eval_idlayer.replay_cache(caches / f'{name}.npz', ref, frozen.TrackerConfig())
                    assert pred.read_bytes() == ref.read_bytes(), (level, seed, name)
                    if level == 'cal500':
                        assert replay_matches(prediction_path(a.cal, name), pred.read_bytes())
                    byte_checks.append([level, seed, name])
                finally:
                    eval_idlayer.SkyTracker = original
            # Canonical ordering is required for retroactive short confirmations.
            lines = pred.read_text().splitlines()
            assert all(len(s.split(',')) == 6 for s in lines)
            lines.sort(key=lambda s: tuple(int(v) for v in s.split(',')[:2]))
            pred.write_text(''.join(s+'\n' for s in lines))
        row = dict(variant=label, params=params, level=level, seed=seed, **pooled(seqs, folder),
                   tracker_ms=float(np.mean(timings)))
        assert row['total'] == 11
        rows.append(row)
        (a.out / 'scores.json').write_text(json.dumps(rows, indent=2)+'\n')
        print(label, level, seed, round(row['metrics']['idf1'], 6), row['returns'], flush=True)
        return row
    for label, params in VARIANTS.items():
        for level, seed, caches in datasets:
            evaluate(label, params, level, seed, caches)
    assert len(byte_checks) == 36
    (a.out / 'byte_checks.json').write_text(json.dumps(byte_checks, indent=2)+'\n')
    # Search both requested combination families, using the branches' tested ranges.
    candidates = ['continuity+birth', 'all']
    for sized in (False, True):
        for cname, frames, growth in [('reference', 2, .5), ('gentle', 1, .25), ('wide', 3, 1.)]:
            for motion in (.1, .05, .2):
                if cname == 'reference' and motion == .1:
                    continue
                label = f'combo_{int(sized)}_{cname}_{motion}'
                params = dict(continuity='on', continuity_reuse_frames=frames,
                              continuity_gate_growth=growth, birth_guard='on', birth_guard_motion_boxes=motion)
                if sized:
                    params.update(SIZE)
                VARIANTS[label] = params
                candidates.append(label)
                evaluate(label, params, 'cal500', 0, a.cal)
    def cal(label):
        return next(r for r in rows if r['variant'] == label and r['level'] == 'cal500')
    best = max(candidates, key=lambda label: (cal(label)['metrics']['idf1'], cal(label)['returns'], -cal(label)['metrics']['num_switches']))
    if best not in ('continuity+birth', 'all'):
        for level, seed, caches in datasets[1:]:
            evaluate(best, VARIANTS[best], level, seed, caches)
    folds = []
    for held in seqs:
        train = [s for s in seqs if s[0] != held[0]]
        training = {label: pooled(train, a.out / label / 'cal500/0') for label in candidates}
        chosen = max(candidates, key=lambda label: (training[label]['metrics']['idf1'], training[label]['returns'], -training[label]['metrics']['num_switches']))
        test = {label: pooled([held], a.out / label / 'cal500/0') for label in ['off', chosen]}
        folds.append(dict(held=held[0], chosen=chosen, params=VARIANTS[chosen], test=test, training=training))
    (a.out / 'lovo.json').write_text(json.dumps(folds, indent=2)+'\n')
    timing = {label: [] for label in ('off', best)}
    for repeat in range(6):
        for label in (list(timing) if repeat % 2 else list(reversed(timing))):
            durations = []
            for name, _, _ in seqs:
                _, times, _ = eval_idlayer.replay_cache(a.cal / f'{name}.npz', a.out / 'timing.txt', TrackerConfig(**VARIANTS[label]))
                durations.extend(times)
            if repeat:
                timing[label].append(float(np.mean(durations)))
    (a.out / 'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
    extra = []
    for cache in sorted(a.extra.glob('*.npz')):
        try:
            eval_idlayer.load_cache(cache)
        except (ValueError, OSError) as e:
            extra.append(dict(video=cache.stem, skipped=str(e)))
            continue
        result = {'video': cache.stem, 'sha256': hashlib.sha256(cache.read_bytes()).hexdigest()}
        with np.load(cache, allow_pickle=False) as archive:
            result['metadata'] = {k: str(archive[k]) for k in archive.files if archive[k].ndim == 0}
        for label in ('off', best):
            result[label] = eval_idlayer.replay_cache(cache, a.out / f'extra_{label}_{cache.stem}.txt', TrackerConfig(**VARIANTS[label]))[0]
        extra.append(result)
    (a.out / 'extra.json').write_text(json.dumps(extra, indent=2)+'\n')
    # Record concrete scored switch events and return changes for diagnosis.
    switches = []
    for label in ('off', 'continuity', 'birth', best):
        for level in ('cal500', 'L0'):
            for name, _, gt in seqs:
                acc = mot_accumulator(gt, a.out / label / level / '0' / f'{name}.txt')
                events = acc.events[acc.events.Type == 'SWITCH']
                switches.append(dict(variant=label, level=level, video=name,
                    switches=[dict(frame=int(idx[0]), gt=int(r.OId), id=int(r.HId)) for idx, r in events.iterrows()]))
    (a.out / 'switches.json').write_text(json.dumps(switches, indent=2)+'\n')
    (a.out / 'selection.json').write_text(json.dumps(dict(best=best, params=VARIANTS[best], candidates=candidates), indent=2)+'\n')
    print('BEST', best, VARIANTS[best], flush=True)


if __name__ == '__main__':
    main()
