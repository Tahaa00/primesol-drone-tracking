"""Detection-only metrics from MOT-format txt files (pure numpy).

GT: frame,id,x,y,w,h,... (1-based frames, left/top/width/height). Predictions: same, conf in column 7.
Outputs mAP50, mAP50-95 (COCO-style, 101 recall points, IoU 0.50..0.95), and precision/recall/F1 at a
fixed confidence (IoU 0.5), overall and per GT width bin (<15, 15-30, >30 px). For a bin both the GT and
the predictions are filtered by their own box width.

python -m eval.detect_map --gt gt.txt --pred pred.txt --conf 0.25 --every 5 --out map.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IOUS = np.round(np.arange(0.5, 0.96, 0.05), 2)
BINS = (("<15", 0.0, 15.0), ("15-30", 15.0, 30.0001), (">30", 30.0001, 1e12))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (n,4), b (m,4) as x,y,w,h -> (n,m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-12)


def _frames(arr):
    return arr[:, 0].astype(int) if len(arr) else np.zeros(0, dtype=int)


def match(gt: np.ndarray, pred: np.ndarray):
    """Greedy per-frame matching in confidence order.

    Returns (conf sorted desc, tp flags (n_pred, n_iou) bool, n_gt). Each GT is used once per IoU threshold.
    """
    gt = np.asarray(gt, dtype=float).reshape(len(gt), -1) if len(gt) else np.zeros((0, 6))
    pred = np.asarray(pred, dtype=float).reshape(len(pred), -1) if len(pred) else np.zeros((0, 7))
    n_gt = len(gt)
    conf_out, tp_out = [], []
    gf, pf = _frames(gt), _frames(pred)
    for f in np.unique(pf):
        p = pred[pf == f]
        p = p[np.argsort(-p[:, 6], kind="stable")]
        g = gt[gf == f]
        iou = _iou(p[:, 2:6], g[:, 2:6])
        tp = np.zeros((len(p), len(IOUS)), dtype=bool)
        for k, thr in enumerate(IOUS):
            used = np.zeros(len(g), dtype=bool)
            for i in range(len(p)):
                if not len(g):
                    break
                cand = np.where(used, -1.0, iou[i])
                j = int(np.argmax(cand))
                if cand[j] >= thr:
                    used[j] = True
                    tp[i, k] = True
        conf_out.append(p[:, 6])
        tp_out.append(tp)
    if not conf_out:
        return np.zeros(0), np.zeros((0, len(IOUS)), dtype=bool), n_gt
    conf, tp = np.concatenate(conf_out), np.concatenate(tp_out)
    order = np.argsort(-conf, kind="stable")
    return conf[order], tp[order], n_gt


def average_precision(tp: np.ndarray, n_gt: int) -> float:
    """COCO-style AP: 101-point interpolated precision over recall."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, pts, side="left")
    vals = np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)
    return float(vals.mean())


def evaluate(gt: np.ndarray, pred: np.ndarray, conf: float = 0.25) -> dict:
    conf_s, tp, n_gt = match(gt, pred)
    nan = float("nan")
    if n_gt == 0:
        ap50 = ap = nan
    else:
        aps = [average_precision(tp[:, k], n_gt) for k in range(len(IOUS))]
        ap50, ap = aps[0], float(np.mean(aps))
    keep = conf_s >= conf
    n_tp = int(tp[keep, 0].sum()) if len(tp) else 0
    n_pred = int(keep.sum())
    fp, fn = n_pred - n_tp, n_gt - n_tp
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_gt if n_gt else nan
    f1 = 2 * p * r / (p + r) if n_gt and (p + r) else 0.0
    return {"map50": ap50, "map50_95": ap, "conf": conf, "precision": p, "recall": r, "f1": f1,
            "tp": n_tp, "fp": fp, "fn": fn, "n_gt": int(n_gt), "n_pred": n_pred}


def evaluate_all(gt: np.ndarray, pred: np.ndarray, conf: float = 0.25, every: int = 1) -> dict:
    gt = np.asarray(gt, dtype=float).reshape(len(gt), -1) if len(gt) else np.zeros((0, 6))
    pred = np.asarray(pred, dtype=float).reshape(len(pred), -1) if len(pred) else np.zeros((0, 7))
    if every > 1:
        gt = gt[(_frames(gt) - 1) % every == 0]
        pred = pred[(_frames(pred) - 1) % every == 0]
    out = evaluate(gt, pred, conf)
    out["every"] = every
    out["by_width"] = {}
    for name, lo, hi in BINS:
        g = gt[(gt[:, 4] >= lo) & (gt[:, 4] < hi)] if len(gt) else gt
        p = pred[(pred[:, 4] >= lo) & (pred[:, 4] < hi)] if len(pred) else pred
        out["by_width"][name] = evaluate(g, p, conf)
    return out


def _nan_to_none(x):
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    return None if isinstance(x, float) and x != x else x


def load_boxes(path, min_cols: int = 6) -> np.ndarray:
    """MOT txt -> float array. GT needs >= 6 columns, predictions >= 7 (conf in column 7)."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for n, ln in enumerate(f, 1):
            if ln.strip():
                rows.append((n, ln.replace(" ", "").strip().split(",")))
    if not rows:
        return np.zeros((0, min_cols), dtype=float)
    for n, r in rows:
        if len(r) < min_cols:
            raise ValueError(f"{path}:{n}: {len(r)} columns, expected >= {min_cols} MOT columns "
                             "(frame,id,x,y,w,h[,conf])")
    width = min(len(r) for _, r in rows)
    return np.array([[float(x) for x in r[:width]] for _, r in rows], dtype=float).reshape(len(rows), width)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--every", type=int, default=1, help="evaluate every k-th frame (1-based: 1, 1+k, ...)")
    ap.add_argument("--out", default=None, help="write JSON here")
    a = ap.parse_args(argv)
    res = evaluate_all(load_boxes(a.gt), load_boxes(a.pred, min_cols=7), a.conf, a.every)
    txt = json.dumps(_nan_to_none(res), indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
