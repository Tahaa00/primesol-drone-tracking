"""MOT scoring (numpy + scipy only): P/R/F1, IDF1, ID switches, MOTA, gap recovery."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

BUCKETS = (("1-14", 1, 14), ("15-59", 15, 59), ("60-149", 60, 149), ("150+", 150, 10**9))


def load_txt(path) -> np.ndarray:
    """Load comma-separated MOT/submission lines -> (N, >=7) float array (empty ok)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = [ln.replace(" ", "").split(",") for ln in f if ln.strip()]
    except FileNotFoundError:
        raise
    if not rows:
        return np.zeros((0, 7), dtype=float)
    width = min(len(r) for r in rows)
    return np.array([[float(x) for x in r[:width]] for r in rows], dtype=float).reshape(len(rows), width)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b: (n,4)/(m,4) as left, top, w, h."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _by_frame(arr: np.ndarray) -> dict:
    d = defaultdict(list)
    for r in arr:
        d[int(r[0])].append(r)
    return {f: np.array(v) for f, v in d.items()}


def _bucket(n: int) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= n <= hi:
            return name
    return "150+"


def score(gt: np.ndarray, pred: np.ndarray, iou_thr: float = 0.5, recovery_window: int = 30) -> dict:
    gt = np.zeros((0, 7)) if np.size(gt) == 0 else np.asarray(gt, dtype=float)
    pred = np.zeros((0, 7)) if np.size(pred) == 0 else np.asarray(pred, dtype=float)
    gf, pf = _by_frame(gt), _by_frame(pred)
    frames = sorted(set(gf) | set(pf))

    tp = fp = fn = idsw = 0
    overlap = defaultdict(int)  # (gt_id, pred_id) -> frames with IoU >= thr
    matches = defaultdict(dict)  # gt_id -> {frame: pred_id}
    last_pred = {}  # gt_id -> last matched pred id
    prev_pair = {}  # gt_id -> pred_id matched in the previous frame (continuity bonus)

    for f in frames:
        g, p = gf.get(f), pf.get(f)
        ng, npred = (0 if g is None else len(g)), (0 if p is None else len(p))
        if ng == 0 or npred == 0:
            fn += ng
            fp += npred
            continue
        iou = _iou_matrix(g[:, 2:6], p[:, 2:6])
        valid = iou >= iou_thr
        for i in range(ng):
            for j in range(npred):
                if valid[i, j]:
                    overlap[(int(g[i, 1]), int(p[j, 1]))] += 1
        bonus = np.zeros_like(iou)
        for i in range(ng):
            pj = prev_pair.get(int(g[i, 1]))
            if pj is not None:
                bonus[i] = (p[:, 1] == pj) * 1.0
        score_m = np.where(valid, iou + bonus + 1.0, 0.0)
        ri, ci = linear_sum_assignment(-score_m)
        m = [(i, j) for i, j in zip(ri, ci) if valid[i, j]]
        tp += len(m)
        fn += ng - len(m)
        fp += npred - len(m)
        newprev = {}
        for i, j in m:
            gid, pid = int(g[i, 1]), int(p[j, 1])
            if gid in last_pred and last_pred[gid] != pid:
                idsw += 1
            last_pred[gid] = pid
            matches[gid][f] = pid
            newprev[gid] = pid
        prev_pair = newprev

    n_gt, n_pred = len(gt), len(pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mota = 1 - (fn + fp + idsw) / n_gt if n_gt else 0.0

    # IDF1: global one-to-one id assignment
    gids = sorted({int(x) for x in gt[:, 1]}) if n_gt else []
    pids = sorted({int(x) for x in pred[:, 1]}) if n_pred else []
    idtp = 0
    if gids and pids:
        gi = {g_: i for i, g_ in enumerate(gids)}
        pi = {p_: i for i, p_ in enumerate(pids)}
        m_ = np.zeros((len(gids), len(pids)))
        for (g_, p_), c in overlap.items():
            m_[gi[g_], pi[p_]] = c
        r, c = linear_sum_assignment(-m_)
        idtp = int(m_[r, c].sum())
    idp = idtp / n_pred if n_pred else 0.0
    idr = idtp / n_gt if n_gt else 0.0
    idf1 = 2 * idtp / (n_gt + n_pred) if n_gt + n_pred else 0.0

    # gaps / recovery
    gaps = []
    gt_frames = defaultdict(list)
    for r_ in gt:
        gt_frames[int(r_[1])].append(int(r_[0]))
    for gid, fl in gt_frames.items():
        fl = sorted(set(fl))
        mf = matches.get(gid, {})
        for a, b in zip(fl[:-1], fl[1:]):
            if b - a <= 1:
                continue
            before = [x for x in mf if x <= a]
            pid_before = mf[max(before)] if before else None
            after = sorted(x for x in mf if b <= x <= b + recovery_window)
            rec = bool(after) and pid_before is not None and mf[after[0]] == pid_before
            gaps.append({"gt_id": gid, "start": a + 1, "end": b - 1, "length": b - a - 1, "recovered": rec})
    by = {name: {"n": 0, "recovered": 0, "rate": None} for name, _, _ in BUCKETS}
    for g_ in gaps:
        e = by[_bucket(g_["length"])]
        e["n"] += 1
        e["recovered"] += int(g_["recovered"])
    for e in by.values():
        e["rate"] = e["recovered"] / e["n"] if e["n"] else None
    rr = sum(g_["recovered"] for g_ in gaps) / len(gaps) if gaps else None

    return {
        "n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "idf1": idf1, "idp": idp, "idr": idr, "id_switches": idsw, "mota": mota,
        "iou_thr": iou_thr, "recovery_window": recovery_window,
        "gaps": gaps, "recovery_by_gap": by, "recovery_rate": rr,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score a submission txt against MOT ground truth")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--recovery-window", type=int, default=30)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = score(load_txt(a.gt), load_txt(a.pred), a.iou, a.recovery_window)
    for k in ("tp", "fp", "fn", "precision", "recall", "f1", "idf1", "idp", "idr", "id_switches", "mota", "recovery_rate"):
        v = res[k]
        print(f"{k:14s} {v:.4f}" if isinstance(v, float) else f"{k:14s} {v}")
    print("gap recovery:", {k: f"{v['recovered']}/{v['n']}" for k, v in res["recovery_by_gap"].items()})
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()
