"""Cached-detection re-entry experiment; 29 fixed settings, two capture groups.

No detector, GT crops, training or per-video settings. Embeddings are memoized
by video/model hashes + frame/box; logical inference calls are still counted.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/case2')]
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.appearance import DINOAppearance
from primesol.evaluation import discover_videos, load_mot, mot_accumulator, score_sequences
from eval_idlayer import load_cache, IDENTITY
from case2_benchmark import score_runs


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def grid():
    # Fixed round-two grid: 1 baseline + 24 tie settings + 2 weak + 1 size + 1 combination.
    configs = [{}]
    configs += [dict(appearance_tiebreak=dict(margin=m, weight=w, pooling=p))
                for m, p, w in itertools.product([.05, .2, .5],
                    ['centroid', 'nearest'], [0., .1, .25, .5])]
    configs += [dict(low_revive_score=s) for s in [.25, .35]]
    configs += [dict(revival_size_gate=5.)]
    configs += [dict(appearance_tiebreak=dict(margin=.2, weight=.25, pooling='nearest'),
                     low_revive_score=.25, revival_size_gate=5.)]
    return configs


class ReplayAppearance:
    def __init__(self, video, model, out, width, height, input_size=224):
        self.cap = cv2.VideoCapture(str(video))
        self.video = video
        self.shape = (height, width, 3)
        self.frame = 0
        self.calls = 0
        self.engine = DINOAppearance(model, input_size)
        self.memo_path = out / (sha(video)[:16] + '_' + sha(model)[:16] + '.npz')
        self.memo = {}
        if self.memo_path.exists():
            with np.load(self.memo_path) as data:
                self.memo = {k: data[k] for k in data.files}
        self.decoded_frame = -1
        self.call_frames = []
        self.pixels = None

    def defer(self, frame, box):
        number = self.frame
        return lambda: self.at(number, box)

    def __call__(self, frame, box):
        return self.at(self.frame, box)

    def at(self, number, box):
        self.calls += 1
        self.call_frames.append(self.frame)
        key = str(number) + '_' + hashlib.sha256(np.asarray(box, np.float64).tobytes()).hexdigest()
        if key not in self.memo:
            if self.decoded_frame != number:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, number - 1)
                ok, self.pixels = self.cap.read()
                if not ok or self.pixels.shape != self.shape:
                    raise ValueError(f'Cannot read source frame {number}: {self.video.name}')
                self.decoded_frame = number
            self.memo[key] = self.engine(self.pixels, box)
        return self.memo[key]

    def close(self):
        self.cap.release()
        np.savez_compressed(self.memo_path, **self.memo)


def replay(cache, output, config, appearance, tracker_class=SkyTracker):
    data = load_cache(cache)
    tracker = tracker_class(float(data['fps']), int(data['width']), int(data['height']), config,
                            **({'appearance': appearance} if config.appearance_enabled else {}))
    if appearance:
        appearance.calls = 0
        appearance.call_frames = []
    order = np.argsort(data['frame_index'], kind='stable')
    dets = np.column_stack([data['boxes'][order], data['scores'][order]])
    cuts = np.searchsorted(data['frame_index'][order], np.arange(1, int(data['n_frames']) + 2))
    with output.open('w') as f:
        for i in range(int(data['n_frames'])):
            if appearance:
                appearance.frame = i + 1
            tracks = tracker.step(dets[cuts[i]:cuts[i+1]], IDENTITY,
                                  **({'frame_bgr': appearance} if config.appearance_enabled else {}))
            for track in tracks:
                line = track.to_mot(img_w=int(data['width']), img_h=int(data['height']))
                if line:
                    f.write(line + '\n')
    return dict(calls=appearance.calls if config.appearance_enabled else 0,
                call_frames=appearance.call_frames if config.appearance_enabled else [],
                frames=int(data['n_frames']))


def grouped_scores(sequences, directory):
    groups = {'easy+medium': [s for s in sequences if not s[0].endswith('_hard')],
              'hard': [s for s in sequences if s[0].endswith('_hard')]}
    return {key: score_sequences([mot_accumulator(gt, directory / (name + '.txt'))
                                 for name, _, gt in seq], [s[0] for s in seq])['OVERALL']
            for key, seq in groups.items()}


def select(results, train):
    baseline = results[0]['groups'][train]['idf1']
    def rank(row):
        names = [r for r in row['rows'] if r['clip'] != 'OVERALL'
                 and (r['clip'].endswith('_hard') == (train == 'hard'))]
        return (sum(r['same_id'] for r in names), row['groups'][train]['idf1'],
                -row['groups'][train]['num_false_positives'], -row['index'])
    eligible = [r for r in results if r['groups'][train]['idf1'] >= baseline - 1e-12]
    return max(eligible, key=rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path)
    parser.add_argument('--input-size', type=int, default=112, choices=[112,126,224])
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    configs = grid()
    protocol = dict(groups=['easy+medium', 'hard'], configs=configs,
                    selection='Max same-ID returns subject to training-group IDF1 >= baseline; then IDF1, fewer FP, grid order',
                    frozen_rule='Freeze easy+medium-selected candidate; promote only if pooled returns improve, pooled IDF1 does not fall and neither held-out direction loses returns or IDF1.',
                    event=dict(min_gap=15, before_window=30, return_window=60, iou=.5))
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    sequences = [s for s in discover_videos(args.videos) if (args.cache_dir / (s[0] + '.npz')).exists()]
    features = {}
    for name, video, gt in sequences:
        d = load_cache(args.cache_dir / (name + '.npz'))
        features[name] = ReplayAppearance(video, args.model, args.out, int(d['width']), int(d['height']), args.input_size)
    baseline_class = None
    if args.baseline_source:
        spec = importlib.util.spec_from_file_location('primesol.original_skytrack', args.baseline_source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        baseline_class = module
    results = []
    try:
        for index, overrides in enumerate(configs):
            directory = args.out / f'config_{index:02}'
            directory.mkdir(exist_ok=True)
            calls = {}
            for name, _, _ in sequences:
                calls[name] = replay(args.cache_dir / (name + '.npz'), directory / (name + '.txt'),
                                     TrackerConfig(**overrides), features[name])
            rows = score_runs(sequences, {str(index): directory}, SimpleNamespace(**protocol['event']), {})
            counts = {name: load_mot(directory / (name + '.txt')).index.get_level_values('Id').nunique()
                      for name, _, _ in sequences}
            for row in rows:
                row['predicted_ids'] = sum(counts.values()) if row['clip'] == 'OVERALL' else counts[row['clip']]
            result = dict(index=index, config=overrides, rows=rows, groups=grouped_scores(sequences, directory), calls=calls)
            results.append(result)
            overall = rows[-1]
            print(index, overrides, 'returns', overall['same_id'], 'IDF1', overall['idf1'], flush=True)
            (args.out / 'results.json').write_text(json.dumps(results, indent=2))
            for feature in features.values():
                np.savez_compressed(feature.memo_path, **feature.memo)
        if baseline_class:
            directory = args.out / 'original_main'
            directory.mkdir(exist_ok=True)
            identical = {}
            for name, _, _ in sequences:
                # Original config has no new fields; core replay does not read them at zero.
                cfg = TrackerConfig()
                replay(args.cache_dir / (name + '.npz'), directory / (name + '.txt'), cfg, None, baseline_class.SkyTracker)
                identical[name] = (directory / (name + '.txt')).read_bytes() == (args.out / 'config_00' / (name + '.txt')).read_bytes()
            (args.out / 'default_identity.json').write_text(json.dumps(identical, indent=2))
            if not all(identical.values()):
                raise RuntimeError('Default differs from baseline')
        logo = {}
        for train, test in [('easy+medium', 'hard'), ('hard', 'easy+medium')]:
            chosen = select(results, train)
            logo[train + ' -> ' + test] = dict(index=chosen['index'], config=chosen['config'],
                baseline=results[0]['groups'][test], held_out=chosen['groups'][test],
                return_rows=[{k:r[k] for k in ['clip','same_id','reentries']} for r in chosen['rows'] if r['clip'] != 'OVERALL'])
        (args.out / 'logo.json').write_text(json.dumps(logo, indent=2))
        candidate = select(results, 'easy+medium')
        baseline = results[0]
        def returns(row, group):
            return sum(r['same_id'] for r in row['rows'] if r['clip'] != 'OVERALL'
                       and (r['clip'].endswith('_hard') == (group == 'hard')))
        promote = (candidate['rows'][-1]['same_id'] > baseline['rows'][-1]['same_id']
                   and candidate['rows'][-1]['idf1'] >= baseline['rows'][-1]['idf1'] - 1e-12)
        for train, test in [('easy+medium', 'hard'), ('hard', 'easy+medium')]:
            chosen = select(results, train)
            promote &= (chosen['groups'][test]['idf1'] >= baseline['groups'][test]['idf1'] - 1e-12
                        and returns(chosen, test) >= returns(baseline, test))
        frozen = candidate if promote else baseline
        (args.out / 'adoption.json').write_text(json.dumps(dict(promoted=bool(promote),
            selected_index=candidate['index'], frozen_index=frozen['index'],
            frozen_config=frozen['config']), indent=2))

        (args.out / 'manifest.json').write_text(json.dumps(dict(hardware=platform.platform() + ' CPU', threads=args.threads,
            input_size=args.input_size, model_sha256=sha(args.model), cache_sha256={p.name:sha(p) for p in args.cache_dir.glob('*.npz')},
            inference_ms=[t for f in features.values() for t in f.engine.durations_ms]), indent=2))
    finally:
        for feature in features.values():
            feature.close()


if __name__ == '__main__':
    main()
