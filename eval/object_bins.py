"""Per-object failure bins: match predictions to GT per frame and report recall / FP-near / ID switches per bin.

    python -m eval.object_bins --gt gt.txt --pred pred.txt [--video clip.mp4] [--conditions conditions.json]
                               [--visibility visibility.csv] --out OUT_DIR

Writes OUT_DIR/object_bins.csv (one row per GT box) and OUT_DIR/object_bins_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.score import _by_frame, _iou_matrix, load_txt

WIDTH_BINS = [("<15", 0.0, 15.0), ("15-30", 15.0, 30.0), ("30-60", 30.0, 60.0), (">60", 60.0, float("inf"))]
VIS_BINS = [("<0.5", 0.0, 0.5), ("0.5-0.9", 0.5, 0.9), (">=0.9", 0.9, float("inf"))]
KNOBS = ("size_px", "speed_mps", "crossing", "weather", "brightness", "occlusion", "birds")
NEAR_WIDTHS = 2.0
EDGE_FRAC = 0.02


def _gray_frames(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def _load_visibility(path):
    out = {}
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[(int(r["frame"]), int(r["id"]))] = float(r["visible_frac"])
    return out


def build_rows(gt, pred, frame_size=None, video=None, conditions=None, visibility=None, clip="clip",
               iou_thr=0.5) -> list[dict]:
    """One dict per GT box. frame_size=(W, H) enables the edge flag (taken from the video when not given)."""
    gt = np.zeros((0, 7)) if np.size(gt) == 0 else np.asarray(gt, float)
    pred = np.zeros((0, 7)) if np.size(pred) == 0 else np.asarray(pred, float)
    gf, pf = _by_frame(gt), _by_frame(pred)
    vis = visibility or {}
    cond = conditions or {}
    stats_fn = gray_iter = None
    if video is not None:
        import cv2
        from eval.realism import box_image_stats
        stats_fn = box_image_stats
        gray_iter = _gray_frames(video)
        if frame_size is None:
            cap = cv2.VideoCapture(str(video))
            frame_size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for r in gt:
        tracks.setdefault(int(r[1]), {})[int(r[0])] = r[2:6]

    def speed(tid, f):
        t = tracks[tid]
        for g in (f - 1, f + 1):
            if g in t:
                a, b = t[f], t[g]
                return float(np.hypot((a[0] + a[2] / 2) - (b[0] + b[2] / 2), (a[1] + a[3] / 2) - (b[1] + b[3] / 2)))
        return 0.0

    knob_cols = {f"k_{k}": cond[k] for k in KNOBS if k in cond}
    rows, last_pid = [], {}
    n_frames = int(max([*gf, *pf], default=0))
    for f in range(1, n_frames + 1):
        gray = next(gray_iter, None) if gray_iter is not None else None
        g, p = gf.get(f), pf.get(f)
        if g is None:
            continue
        matched, used_p = {}, set()
        if p is not None and len(p):
            iou = _iou_matrix(g[:, 2:6], p[:, 2:6])
            for i, j in zip(*linear_sum_assignment(-iou)):
                if iou[i, j] >= iou_thr:
                    matched[i] = j
                    used_p.add(j)
        gcen = g[:, 2:4] + g[:, 4:6] / 2
        # unmatched predictions within 2 widths of a GT box count as FP-near for the nearest GT box
        fp_near = np.zeros(len(g), int)
        if p is not None:
            for j in range(len(p)):
                if j in used_p:
                    continue
                pc = p[j, 2:4] + p[j, 4:6] / 2
                d = np.hypot(*(gcen - pc).T) / np.maximum(g[:, 4], 1e-9)
                k = int(np.argmin(d))
                if d[k] <= NEAR_WIDTHS:
                    fp_near[k] += 1
        for i, r in enumerate(g):
            tid = int(r[1])
            x, y, w, h = r[2:6]
            dist = np.hypot(*(gcen - gcen[i]).T)
            near = bool(np.any((dist > 0) & (dist <= NEAR_WIDTHS * w)))
            edge = False
            if frame_size:
                mx, my = EDGE_FRAC * frame_size[0], EDGE_FRAC * frame_size[1]
                edge = bool(x <= mx or y <= my or x + w >= frame_size[0] - mx or y + h >= frame_size[1] - my)
            contrast = None
            if stats_fn is not None and gray is not None:
                s = stats_fn(gray, (x, y, w, h))
                contrast = None if s is None else s["contrast"]
            sw = 0
            if i in matched:
                pid = int(p[matched[i], 1])
                if tid in last_pid and last_pid[tid] != pid:
                    sw = 1
                last_pid[tid] = pid
            rows.append(dict(clip=clip, frame=f, id=tid, width=float(w), speed_px=speed(tid, f), contrast=contrast,
                             visible_frac=vis.get((f, tid)), near_crossing=near, edge=edge,
                             matched=int(i in matched), fp_near=int(fp_near[i]), id_switch=sw, **knob_cols))
    return rows


def _stat(rows):
    n = len(rows)
    return dict(n=n, recall=sum(r["matched"] for r in rows) / n if n else None,
                fp_near_rate=sum(r["fp_near"] for r in rows) / n if n else None,
                id_switches=int(sum(r["id_switch"] for r in rows)))


def _terciles(vals):
    arr = np.array([v for v in vals if v is not None], float)
    if len(arr) < 3:
        return None
    e1, e2 = (float(x) for x in np.quantile(arr, [1 / 3, 2 / 3]))
    if e1 == e2:
        return None
    return [(f"low (<{e1:.3g})", -float("inf"), e1), (f"mid ({e1:.3g}..{e2:.3g})", e1, e2),
            (f"high (>={e2:.3g})", e2, float("inf"))]


def summarize(rows) -> dict:
    """Overall + per-dimension bins. Every bin carries n, recall, fp_near_rate, id_switches and lo/hi or value."""
    res = {"overall": _stat(rows), "dims": {}}
    if not rows:
        return res

    def add(dim, groups):
        d = {lab: {**meta, **_stat([rows[i] for i in idx])} for lab, (meta, idx) in groups.items() if idx}
        if d:
            res["dims"][dim] = d

    def numeric(dim, vals, bins):
        if bins:
            add(dim, {lab: ({"lo": lo, "hi": hi},
                            [i for i, v in enumerate(vals) if v is not None and lo <= v < hi])
                      for lab, lo, hi in bins})

    def categorical(dim, vals):
        keys = {v for v in vals if isinstance(v, (str, bool, int, float))}
        add(dim, {str(k): ({"value": k}, [i for i, v in enumerate(vals) if v == k]) for k in keys})

    numeric("width", [r["width"] for r in rows], WIDTH_BINS)
    numeric("speed_px", [r["speed_px"] for r in rows], _terciles([r["speed_px"] for r in rows]))
    numeric("contrast", [r["contrast"] for r in rows], _terciles([r["contrast"] for r in rows]))
    if any(r["visible_frac"] is not None for r in rows):
        numeric("visible_frac", [r["visible_frac"] for r in rows], VIS_BINS)
    for flag in ("near_crossing", "edge"):
        categorical(flag, [r[flag] for r in rows])
    for col in [c for c in rows[0] if c.startswith("k_")]:
        vals = [r.get(col) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums) and len(set(nums)) > 3:
            numeric(col, vals, _terciles(vals))
        else:
            categorical(col, vals)
    return res


def write_outputs(rows, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) if rows else ["clip", "frame", "id"]
    with open(out / "object_bins.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    summary = summarize(rows)
    (out / "object_bins_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def load_rows_csv(path) -> list[dict]:
    """Read object_bins.csv back with types restored."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            o = {}
            for k, v in r.items():
                if v == "":
                    o[k] = None
                elif v in ("True", "False"):
                    o[k] = v == "True"
                else:
                    try:
                        o[k] = int(v)
                    except ValueError:
                        try:
                            o[k] = float(v)
                        except ValueError:
                            o[k] = v
            rows.append(o)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--video")
    ap.add_argument("--conditions")
    ap.add_argument("--visibility")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cond = json.loads(Path(a.conditions).read_text(encoding="utf-8")) if a.conditions else {}
    rows = build_rows(load_txt(a.gt), load_txt(a.pred), video=a.video, conditions=cond,
                      visibility=_load_visibility(a.visibility), clip=Path(a.gt).parent.name or "clip")
    print(json.dumps(write_outputs(rows, a.out)["overall"]))


if __name__ == "__main__":
    main()
