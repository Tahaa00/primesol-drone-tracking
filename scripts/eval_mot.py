"""MOT metrics (IDF1, MOTA, ID switches) for Fara detection.txt, archived MOT predictions and GT.

python scripts/eval_mot.py --gt data/gt/seq1.txt --pred data/seq1/detection.txt
"""
import argparse

import numpy as np
import pandas as pd

if not hasattr(np, "asfarray"):  # NumPy 2 removed it; motmetrics 1.4 still calls it
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import motmetrics as mm


def load_mot(path):
    """Load MOT boxes, retaining rows whose optional confidence is absent."""
    columns = ["FrameId", "Id", "X", "Y", "Width", "Height", "Confidence", "ClassId", "Visibility"]
    try:
        data = pd.read_csv(path, sep=r"\s+|,", header=None, engine="python")
    except pd.errors.EmptyDataError:
        data = pd.DataFrame(columns=range(6))
    # This scorer is also copied by itself to Colab. Keep it standalone.
    count = data.shape[1]
    if count == 8:
        data.columns = [*columns[:6], "TimeGotFrame", "TimeAnswer"]
        data = data.loc[data["Id"] != -1]
    elif count in (6, 7, 9):
        data.columns = columns[:count]
    else:
        raise ValueError("Expected Fara results or MOT data with 6, 7 or 9 columns")
    data = data.reindex(columns=columns + (["TimeGotFrame", "TimeAnswer"] if count == 8 else []))
    data["Confidence"] = data["Confidence"].fillna(1)
    # Match motmetrics' MOTChallenge loader coordinate convention for both files.
    data[["X", "Y"]] -= 1
    return data[data["Confidence"] >= -1].set_index(["FrameId", "Id"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--iou", type=float, default=0.5)
    a = p.parse_args()
    gt = load_mot(a.gt)
    pr = load_mot(a.pred)
    acc = mm.utils.compare_to_groundtruth(gt, pr, "iou", distth=1 - a.iou)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "mota", "motp", "num_switches", "num_false_positives", "num_misses"], name="seq")
    print(mm.io.render_summary(s, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
    r = s.iloc[0]
    print(f"\nRESULTS.md row: | IDF1 {r.idf1:.3f} | MOTA {r.mota:.3f} | IDsw {int(r.num_switches)} |")


if __name__ == "__main__":
    main()
