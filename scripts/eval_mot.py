"""MOT metrics (IDF1, MOTA, ID switches) from Fara's nine-column gt.txt format.

python scripts/eval_mot.py --gt data/gt/seq1.txt --pred runs/pred/seq1.txt
"""
import argparse

import numpy as np

if not hasattr(np, "asfarray"):  # NumPy 2 removed it; motmetrics 1.4 still calls it
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import motmetrics as mm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--iou", type=float, default=0.5)
    a = p.parse_args()
    gt = mm.io.loadtxt(a.gt, fmt="mot15-2D", min_confidence=-1)
    pr = mm.io.loadtxt(a.pred, fmt="mot15-2D", min_confidence=-1)
    acc = mm.utils.compare_to_groundtruth(gt, pr, "iou", distth=1 - a.iou)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "mota", "motp", "num_switches", "num_false_positives", "num_misses"], name="seq")
    print(mm.io.render_summary(s, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
    r = s.iloc[0]
    print(f"\nRESULTS.md row: | IDF1 {r.idf1:.3f} | MOTA {r.mota:.3f} | IDsw {int(r.num_switches)} |")


if __name__ == "__main__":
    main()
