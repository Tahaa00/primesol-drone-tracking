#!/usr/bin/env python3
"""Foreground calibrated-cache causal sweep, LOVO selection and CPU timing.

Only the supplied practice root is scored. Raw scores are calibrated in memory;
source data is never changed. --start/--stop split the grid into bounded runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src')]
from eval_idlayer import load_cache, IDENTITY
from run_pipeline import OrderedResults, latency_summary
from primesol.branchfilter import BranchFilter, FrameBuffer
from primesol.skytrack import SkyTracker, TrackerConfig
from primesol.trust_gate import TrustGate
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences
from primesol.hailo_detect import ScoreCalibration


def configurations():
    rows = []
    for seconds in [None, .1, .25, .5, .75, 1.]:
        for gate in ([0, 1, 2, 3, 4, 5, 6, 8, 10] if seconds is None else [0]):
            for bridge in [False, True]:
                for velocity in [False, True]:
                    label = (f'n{gate}' if seconds is None else f's{seconds:g}') + f'_b{int(bridge)}v{int(velocity)}'
                    rows.append((label, dict(realtime=True, output_min_support_frames=gate,
                        output_min_support_s=seconds or 0., reentry_motion_bridge=bridge,
                        active_velocity_evidence=velocity)))
    # Diagnostic causal alternative to tentative ID confirmation: assign on
    # the first confident observation, without later relabeling/backfill.
    for bridge in [False, True]:
        for velocity in [False, True]:
            rows.append((f'instant_b{int(bridge)}v{int(velocity)}', dict(realtime=True,
                confirm_s=0., reentry_motion_bridge=bridge, active_velocity_evidence=velocity)))
    return rows


def replay(data, prediction, cfg, limit=None, *, video=None, trust_gate=None):
    """Use the production result writer; time step + format + write + flush.

    Input grouping/loading and detector/decode/stabilization are excluded.
    EOF is called for prefix runs too, to expose any retroactive finalization.
    """
    n = len(data['frames']) if limit is None else min(limit, len(data['frames']))
    tracker = SkyTracker(float(data['fps']), int(data['width']), int(data['height']), cfg)
    indices = data['frame_index']
    grouped = [np.column_stack((data['boxes'][indices == i], data['scores'][indices == i]))
               for i in range(1, n + 1)]
    cap = None
    buf = None
    if trust_gate is not None:
        if video is None:
            raise ValueError('trust_gate requires video')
        trust_gate.reset()
        buf = FrameBuffer()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f'Cannot open source video: {video}')
    elapsed = []
    try:
        with Path(prediction).open('w') as handle:
            results = OrderedResults(handle, int(data['width']), int(data['height']), realtime=cfg.realtime)
            for frame, dets in enumerate(grouped, 1):
                if cap is not None:
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f'Short read at frame {frame}: {video}')
                start = time.perf_counter()
                packet = SimpleNamespace(started=start, time_got_frame=time.time())
                if buf is not None:
                    buf.push(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                tracks = tracker.step(dets, IDENTITY, False)
                if trust_gate is not None:
                    tracks = trust_gate.filter(buf.stack(), tracks, tracker.tracks)
                results.update(frame, packet, tracks, tracker.pending_output_frames(), time.time())
                elapsed.append((time.perf_counter() - start) * 1000)
            results.finish()
    finally:
        if cap is not None:
            cap.release()
    return elapsed


def pool_metrics(scores, names):
    # Persist sufficient identity counts for exact pooled training selection.
    tp = sum(scores[n]['idtp'] for n in names)
    fp = sum(scores[n]['idfp'] for n in names)
    fn = sum(scores[n]['idfn'] for n in names)
    return 2 * tp / (2 * tp + fp + fn)


def choose(rows, names):
    # Held-out GT is absent from this ranking; stable ties prefer smaller gates,
    # then fewer optional controls (the order in configurations()).
    return max(rows, key=lambda row: pool_metrics(row['scores'], names))


def score(accs, names):
    import motmetrics as mm
    result = score_sequences(accs, names)
    counts = mm.metrics.create().compute_many(accs, names=names,
                   metrics=['idtp', 'idfp', 'idfn'], generate_overall=True)
    for name in result:
        result[name].update({key: float(counts.loc[name, key]) for key in counts.columns})
    return result


def evaluate_cnn_gate(args, sequences, names, caches, hashes):
    cv2.setNumThreads(1)
    bf = BranchFilter(args.cnn_model)
    gate = TrustGate(bf, args.cnn_trust_gate, align='global', window=args.cnn_trust_window)
    cfg = TrackerConfig(realtime=True, output_min_support_frames=0, output_min_support_s=0.0,
                        reentry_motion_bridge=True, active_velocity_evidence=True)
    win_tag = f'_w{args.cnn_trust_window}' if args.cnn_trust_window is not None else ''
    gate_dir = args.out / f'cnn_gate_{args.cnn_trust_gate:g}{win_tag}'
    base_dir = args.out / 'no_gate'
    gate_dir.mkdir(exist_ok=True)
    base_dir.mkdir(exist_ok=True)
    gate_accs, base_accs = [], []
    timing, base_timing, prefix_checks, pooled, base_pooled = {}, {}, [], [], []
    total_calls, total_patches, total_suppressed = 0, 0, 0
    for name, video, gt in sequences:
        pred = gate_dir / f'{name}.txt'
        base_pred = base_dir / f'{name}.txt'
        elapsed = replay(caches[name], pred, cfg, video=video, trust_gate=gate)
        total_calls += gate.calls
        total_patches += gate.patches
        total_suppressed += gate.suppressed
        timing[name] = latency_summary(elapsed)
        pooled.extend(elapsed)
        base_elapsed = replay(caches[name], base_pred, cfg)
        base_timing[name] = latency_summary(base_elapsed)
        base_pooled.extend(base_elapsed)
        gate_accs.append(mot_accumulator(gt, pred))
        base_accs.append(mot_accumulator(gt, base_pred))
        full = [','.join(line.split(',')[:6]) for line in pred.read_text().splitlines()]
        n_frames = len(caches[name]['frames'])
        for k in sorted({1, 2, 3, 10, 22, 23, 50, 100, n_frames // 2, n_frames - 1}):
            prefix = gate_dir / f'prefix_{name}.txt'
            replay(caches[name], prefix, cfg, limit=k, video=video, trust_gate=gate)
            got = [','.join(line.split(',')[:6]) for line in prefix.read_text().splitlines()]
            assert got == [line for line in full if int(line.split(',')[0]) <= k], (name, k)
            prefix_checks.append(dict(video=name, k=k, passed=True))
    result = dict(
        hardware=f'{platform.system()} {platform.machine()} CPU',
        input_sha256=hashes,
        cnn_model=str(args.cnn_model),
        cnn_trust_gate=args.cnn_trust_gate,
        cnn_trust_window=args.cnn_trust_window,
        backend=bf.backend,
        cnn_calls=total_calls,
        cnn_patches=total_patches,
        cnn_suppressed=total_suppressed,
        cnn_total_ms=bf.total_ms,
        no_gate=score(base_accs, names),
        cnn_gate=score(gate_accs, names),
        cpu_ms=timing,
        pooled_cpu_ms=dict(samples=len(pooled), **latency_summary(pooled)),
        no_gate_pooled_cpu_ms=dict(samples=len(base_pooled), **latency_summary(base_pooled)),
        prefix_checks=prefix_checks,
    )
    (args.out / 'cnn_gate_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', required=True, type=Path)
    p.add_argument('--videos', required=True, type=Path)
    p.add_argument('--score-calibration', default=None)
    p.add_argument('--hef', default=None, help='Local HEF for calibration hash check; never executed')
    p.add_argument('--cnn-model', type=Path, default=None, help='Optional temporal CNN ONNX for causal trust gate')
    p.add_argument('--cnn-trust-gate', type=float, default=None, help='Causal per-ID CNN trust threshold in [0, 1]')
    p.add_argument('--cnn-trust-window', type=int, default=None, help='Sliding window length (>= 1) for CNN trust gate mean; requires --cnn-trust-gate')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int, default=60)
    p.add_argument('--finalize', action='store_true')
    args = p.parse_args()
    if bool(args.score_calibration) != bool(args.hef):
        p.error('--score-calibration and --hef must be provided together')
    if (args.cnn_model is None) != (args.cnn_trust_gate is None):
        p.error('--cnn-model and --cnn-trust-gate must be provided together')
    if args.cnn_trust_gate is not None and (not np.isfinite(args.cnn_trust_gate) or not 0 <= args.cnn_trust_gate <= 1):
        p.error('--cnn-trust-gate must be finite and in [0, 1]')
    if args.cnn_trust_window is not None:
        if args.cnn_trust_gate is None:
            p.error('--cnn-trust-window requires --cnn-trust-gate')
        if args.cnn_trust_window < 1:
            p.error('--cnn-trust-window must be >= 1')
    args.out.mkdir(parents=True, exist_ok=True)
    sequences = discover_videos(args.videos)
    names = [name for name, _, _ in sequences]
    cal = ScoreCalibration(args.score_calibration, args.hef) if args.score_calibration else None
    caches = {}
    hashes = {}
    for name in names:
        source = args.cache_dir / f'{name}.npz'
        data = load_cache(source)
        if cal is not None:
            data['scores'] = cal(data['scores']).astype(np.float32)
        caches[name] = data
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.cnn_trust_gate is not None:
        evaluate_cnn_gate(args, sequences, names, caches, hashes)
        return
    for label, overrides in configurations()[args.start:args.stop]:
        path = args.out / label
        path.mkdir(exist_ok=True)
        accs, timing = [], {}
        for name, _, gt in sequences:
            pred = path / f'{name}.txt'
            elapsed = replay(caches[name], pred, TrackerConfig(**overrides))
            timing[name] = latency_summary(elapsed)
            accs.append(mot_accumulator(gt, pred))
        row = dict(label=label, overrides=overrides, scores=score(accs, names), cpu_ms=timing)
        (path/'metrics.json').write_text(json.dumps(row, indent=2) + '\n')
        print(label, round(row['scores']['OVERALL']['idf1'], 6), flush=True)
    if args.finalize:
        rows = [json.loads((args.out/label/'metrics.json').read_text()) for label, _ in configurations()]
        best = choose(rows, names)
        folds, accs = {}, []
        for held, _, gt in sequences:
            selected = choose(rows, [n for n in names if n != held])
            folds[held] = dict(label=selected['label'],
                training_idf1=pool_metrics(selected['scores'], [n for n in names if n != held]),
                held_out=selected['scores'][held])
            accs.append(mot_accumulator(gt, args.out/selected['label']/f'{held}.txt'))
        timing, prefix_checks, pooled = {}, [], []
        for name in names:
            samples = []
            for repeat in range(3):
                pred = args.out/f'timing_{name}.txt'
                samples.extend(replay(caches[name], pred, TrackerConfig(**best['overrides'])))
            timing[name] = dict(samples=len(samples), **latency_summary(samples))
            pooled.extend(samples)
            full = [','.join(line.split(',')[:6]) for line in pred.read_text().splitlines()]
            for k in sorted({1, 2, 3, 10, 22, 23, 50, 100, len(caches[name]['frames'])//2, len(caches[name]['frames'])-1}):
                prefix = args.out/f'prefix_{name}.txt'
                replay(caches[name], prefix, TrackerConfig(**best['overrides']), limit=k)
                got = [','.join(line.split(',')[:6]) for line in prefix.read_text().splitlines()]
                assert got == [line for line in full if int(line.split(',')[0]) <= k], (name, k)
                prefix_checks.append(dict(video=name, k=k, passed=True))
        result = dict(hardware=f'{platform.system()} {platform.machine()} CPU',
            input_sha256=hashes, best=best, folds=folds, pooled_lovo=score_sequences(accs,names)['OVERALL'],
            cpu_ms=timing, pooled_cpu_ms=dict(samples=len(pooled), **latency_summary(pooled)),
            prefix_checks=prefix_checks, configurations=len(rows))
        # Gate-only LOVO conditions on the two already-deployed motion controls;
        # report it separately from selecting all controls on each training fold.
        fixed = [r for r in rows if r['overrides'].get('reentry_motion_bridge')
                 and r['overrides'].get('active_velocity_evidence')
                 and 'confirm_s' not in r['overrides']]
        gate_folds, gate_accs = {}, []
        for held, _, gt in sequences:
            selected = choose(fixed, [n for n in names if n != held])
            gate_folds[held] = dict(label=selected['label'], held_out=selected['scores'][held])
            gate_accs.append(mot_accumulator(gt, args.out/selected['label']/f'{held}.txt'))
        result['gate_only_lovo'] = dict(folds=gate_folds,
            pooled=score_sequences(gate_accs,names)['OVERALL'])
        (args.out/'grid.json').write_text(json.dumps(rows, indent=2)+'\n')
        (args.out/'selection.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
