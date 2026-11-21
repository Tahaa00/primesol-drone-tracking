"""Explain six-column MOT predictions using the production IoU/motmetrics scorer.

Writes frame_events.csv, gt_frames.csv, coverage.csv and summary.json. Temporal
MATCH/SWITCH events and global IDF1 assignment are deliberately reported separately:
a locally matched box can still be an IDFP/IDFN under the global assignment.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import motmetrics as mm
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.evaluation import load_mot, mot_accumulator, score_sequences


def diagnose(gt, pred, out, iou=0.5):
    if not 0 < iou <= 1:
        raise ValueError("iou must be in (0,1]")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    truth, predictions = load_mot(gt), load_mot(pred)
    acc = mot_accumulator(gt, pred, iou)
    events = acc.events.reset_index()
    events.to_csv(out / 'frame_events.csv', index=False)
    assignment = mm.metrics.create().compute(acc, metrics=['id_global_assignment'], return_dataframe=False)['id_global_assignment']
    oids = sorted(truth.index.get_level_values('Id').unique())
    hids = sorted(predictions.index.get_level_values('Id').unique())
    global_map = {int(oids[r]): int(hids[c]) for r, c in zip(assignment['rids'], assignment['cids'])
                  if r < len(oids) and c < len(hids)}
    matched = events[events.Type.isin(['MATCH', 'SWITCH'])]
    rows, segments, objects = [], [], {}
    for oid in oids:
        observed = matched[matched.OId == oid].set_index('FrameId')
        frames = sorted(truth.xs(oid, level='Id').index)
        previous_matched, ever_matched, previous_frame = False, False, None
        fragments, swaps, misses = 0, 0, 0
        coverage = {}
        for frame in frames:
            hit = frame in observed.index
            hid = int(observed.loc[frame, 'HId']) if hit else None
            event = str(observed.loc[frame, 'Type']) if hit else 'MISS'
            fragment = bool(hit and ever_matched and not previous_matched)
            fragments += fragment
            swaps += event == 'SWITCH'
            misses += not hit
            if hit:
                coverage[hid] = coverage.get(hid, 0) + 1
                ever_matched = True
            rows.append(dict(frame=int(frame), gt_id=int(oid), pred_id=hid, event=event,
                             fn=int(not hit), switch=int(event == 'SWITCH'), fragment=int(fragment),
                             global_id_match=int(hit and global_map.get(int(oid)) == hid)))
            if (segments and segments[-1]['gt_id'] == int(oid) and segments[-1]['pred_id'] == hid
                    and previous_frame is not None and frame == previous_frame + 1):
                segments[-1]['end'] = int(frame)
                segments[-1]['frames'] += 1
            else:
                segments.append(dict(gt_id=int(oid), pred_id=hid, start=int(frame), end=int(frame), frames=1))
            previous_matched, previous_frame = hit, frame
        objects[int(oid)] = dict(gt_frames=len(frames), fn=misses, switches=swaps, fragments=fragments,
                                 predicted_coverage=coverage, global_pred_id=global_map.get(int(oid)))
    pd.DataFrame(rows).to_csv(out / 'gt_frames.csv', index=False)
    pd.DataFrame(segments).to_csv(out / 'coverage.csv', index=False)
    frame_rows = []
    fragments_by_frame = Counter(row["frame"] for row in rows if row["fragment"])
    all_frames = sorted(set(truth.index.get_level_values('FrameId')) | set(predictions.index.get_level_values('FrameId')))
    for frame in all_frames:
        e = events[events.FrameId == frame]
        frame_rows.append(dict(frame=int(frame), fn=int((e.Type == 'MISS').sum()),
                               fp=int((e.Type == 'FP').sum()), switches=int((e.Type == 'SWITCH').sum()),
                               fragments=fragments_by_frame[frame],
                               fp_ids=[int(x) for x in e.loc[e.Type == 'FP', 'HId']]))
    pd.DataFrame(frame_rows).to_csv(out / 'frames.csv', index=False)
    identity = mm.metrics.create().compute(acc, metrics=["idtp", "idfp", "idfn"], return_dataframe=False)
    summary = dict(identity_metrics={k: int(v) for k, v in identity.items()}, metrics=score_sequences([acc], ['sequence'])['sequence'],
                   global_id_assignment=global_map, gt_ids=objects,
                   predicted_ids={int(hid): dict(frames=len(predictions.xs(hid, level='Id')),
                       fp=int(((events.Type == 'FP') & (events.HId == hid)).sum())) for hid in hids})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred', required=True)
    parser.add_argument('--gt', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--iou', type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.gt, args.pred, args.out, args.iou), indent=2))


if __name__ == '__main__':
    main()
