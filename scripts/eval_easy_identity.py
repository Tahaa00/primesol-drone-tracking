"""Paired motion-bridge baseline / measured active-speed replay and LOVO.

No per-sequence parameters. Ties select baseline. Extra caches must already be
score-calibrated; this script never modifies inputs. All timings are CPU tracker
only, excluding detector and I/O, and do not establish Pi end-to-end cost.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src')]
from eval_idlayer import replay_cache
from eval_motion_bridge import select_training
from diagnose_frames import diagnose
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences
from primesol.skytrack import TrackerConfig


def track_counts(path):
    mot = np.loadtxt(path, delimiter=',', ndmin=2) if path.stat().st_size else np.empty((0,6))
    ids = np.unique(mot[:,1])
    segments = sum(1 + int((np.diff(mot[mot[:,1] == hid,0]) > 1).sum()) for hid in ids)
    return dict(ids=len(ids), tracks=segments, mean_track_length=len(mot)/segments if segments else 0.)


def evaluate(cache_dir, videos, out, extra_cache_dir=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    seq = discover_videos(videos); names = [s[0] for s in seq]
    rows, accumulators = [], {}
    for label, enabled in [('baseline',False),('active_velocity_evidence',True)]:
        dest = out/label; dest.mkdir(exist_ok=True)
        cfg = TrackerConfig(reentry_motion_bridge=True, active_velocity_evidence=enabled)
        acc, timings = [], []
        for name,_,gt in seq:
            pred = dest/(name+'.txt')
            row,_,_ = replay_cache(Path(cache_dir)/(name+'.npz'),pred,cfg)
            timings.append(row)
            acc.append(mot_accumulator(gt,pred))
            if name.endswith('easy'):
                diagnose(gt,pred,dest/'diagnosis')
        scores = score_sequences(acc,names)
        training = {held: score_sequences([a for a,n in zip(acc,names) if n != held],
                     [n for n in names if n != held])['OVERALL'] for held in names}
        training['ALL'] = scores['OVERALL']
        rows.append(dict(label=label,scores=scores,training=training,timing=timings))
        accumulators[label] = dict(zip(names,acc))
    folds, held_acc = {}, []
    for held in names:
        chosen = select_training(rows,[n for n in names if n != held])
        folds[held] = dict(selected=chosen['label'],held_out_idf1=chosen['scores'][held]['idf1'])
        held_acc.append(accumulators[chosen['label']][held])
    extra = {}
    if extra_cache_dir:
        for label,enabled in [('baseline',False),('active_velocity_evidence',True)]:
            dest = out/('extra_'+label); dest.mkdir(exist_ok=True)
            extra[label] = {}
            for p in sorted(Path(extra_cache_dir).glob('*.npz')):
                pred = dest/(p.stem+'.txt')
                replay_cache(p,pred,TrackerConfig(reentry_motion_bridge=True,active_velocity_evidence=enabled))
                extra[label][p.stem] = track_counts(pred)
        if not extra['baseline']:
            raise ValueError('No extra caches found')
    result = dict(rows=rows,best=select_training(rows,names)['label'],folds=folds,
                  pooled_lovo=score_sequences(held_acc,names)['OVERALL'],extra=extra)
    (out/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(best=result['best'],folds=folds,pooled_lovo=result['pooled_lovo'],extra=extra),indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir',required=True)
    p.add_argument('--videos',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--extra-cache-dir')
    a=p.parse_args()
    evaluate(a.cache_dir,a.videos,a.out,a.extra_cache_dir)
