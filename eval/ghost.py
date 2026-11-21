"""Re-identification after exit/re-entry: nearest-dormant vs N-ID rule vs ghost regions.

All three share SimpleTracker's frame-to-frame matching (the nearest/ghost modes copy its
update() unchanged and only replace the step that re-associates *unmatched* detections with
dormant tracks). Detections are simulated from GT, so only association is tested.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.score import BUCKETS, load_txt, score
from eval.tracker import _BIG, SimpleTracker, _box_at, _iou, _Track

R0 = 30.0          # ghost radius at t=0 (px)
T_STOP = 30        # ghost velocity extrapolation stops after this many frames (~1 s)
HIST = 8           # visible frames used to measure the velocity
GATE_NEAREST = 300.0  # px: nearest-dormant method starts a new ID beyond this


def measure_velocity(pts) -> np.ndarray:
    """pts: list of (frame, cx, cy) of the last visible frames -> px/frame."""
    if len(pts) < 2:
        return np.zeros(2)
    (f0, x0, y0), (f1, x1, y1) = pts[0], pts[-1]
    dt = max(f1 - f0, 1)
    return np.array([x1 - x0, y1 - y0]) / dt


def ghost_center(pts, frame, t_stop=T_STOP, cams=None) -> np.ndarray:
    """Predicted centre at `frame` of a track last seen at pts[-1] (velocity stops after t_stop frames).

    cams: optional list of 3x3 affines frame-0 -> frame-k (index = frame); moves the ghost with the camera.
    """
    f_last, cx, cy = pts[-1]
    t = max(frame - f_last, 0)
    c = np.array([cx, cy]) + measure_velocity(pts) * min(t, t_stop)
    if cams is not None and 0 <= f_last < len(cams) and 0 <= frame < len(cams):
        m = np.asarray(cams[frame], float) @ np.linalg.inv(np.asarray(cams[f_last], float))
        c = (m @ np.array([c[0], c[1], 1.0]))[:2]
    return c


def radius(t, k, r0=R0):
    return r0 + k * t


class ReassocTracker(SimpleTracker):
    """SimpleTracker whose dormant-track re-association is 'nearest' or 'ghost'."""

    def __init__(self, mode="ghost", k=3.0, r0=R0, t_stop=T_STOP, cams=None, gate=GATE_NEAREST, **kw):
        super().__init__(**kw)
        assert mode in ("nearest", "ghost")
        self.mode, self.k, self.r0, self.t_stop, self.cams, self.gate = mode, k, r0, t_stop, cams, gate
        self._hist: dict[int, deque] = {}

    def _note(self, t):
        self._hist.setdefault(t.id, deque(maxlen=HIST)).append((t.last, float(t.c[0]), float(t.c[1])))

    def _pick(self, dets_idx, dets, dormant, frame_idx):
        """-> {det j: track index i} for the unmatched detections."""
        if not dets_idx or not dormant:
            return {}
        cost = np.full((len(dets_idx), len(dormant)), _BIG)
        near = np.full_like(cost, _BIG)
        for a, j in enumerate(dets_idx):
            dc = np.array([(dets[j, 0] + dets[j, 2]) / 2, (dets[j, 1] + dets[j, 3]) / 2])
            for b, i in enumerate(dormant):
                t = self.tracks[i]
                if self.mode == "nearest":
                    d = float(np.linalg.norm(dc - t.c))
                    near[a, b] = d
                    if d < self.gate:
                        cost[a, b] = d
                else:
                    gc = ghost_center(self._hist[t.id], frame_idx, self.t_stop, self.cams)
                    d = float(np.linalg.norm(dc - gc))
                    near[a, b] = d
                    r = radius(frame_idx - t.last, self.k, self.r0)
                    if d < r:
                        cost[a, b] = d / r
        out = {}
        for a, b in zip(*linear_sum_assignment(cost)):
            if cost[a, b] < _BIG:
                out[dets_idx[a]] = dormant[b]
        if self.max_drones is not None:  # N-ID cap: fall back to the nearest ghost / last position
            left_d = [a for a, j in enumerate(dets_idx) if j not in out]
            left_t = [b for b, i in enumerate(dormant) if i not in out.values()]
            if left_d and left_t:
                sub = near[np.ix_(left_d, left_t)]
                for a, b in zip(*linear_sum_assignment(sub)):
                    out[dets_idx[left_d[a]]] = dormant[left_t[b]]
        return out

    def update(self, dets, frame_idx):
        dets = np.asarray(dets, dtype=float).reshape(-1, 5) if np.size(dets) else np.zeros((0, 5))
        dets = dets[dets[:, 4] >= self.conf_thr]
        dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        if self.max_drones is not None:
            dets = dets[: self.max_drones]
        nt, nd = len(self.tracks), len(dets)
        preds = [t.predict(frame_idx) for t in self.tracks]

        # --- frame-to-frame matching: identical to SimpleTracker.update ---
        matched_t, matched_d = {}, set()
        if nt and nd:
            cost = np.full((nt, nd), _BIG)
            for i, t in enumerate(self.tracks):
                pbox = _box_at(preds[i], t.wh)
                for j in range(nd):
                    d = dets[j]
                    dc = np.array([(d[0] + d[2]) / 2, (d[1] + d[3]) / 2])
                    dist = float(np.linalg.norm(dc - preds[i]))
                    size = max(np.sqrt(max(d[2] - d[0], 1) * max(d[3] - d[1], 1)), 1.0)
                    limit = self.dist_px * max(1.0, size / 50.0) * (1 + min(t.misses, 30) / 10.0)
                    iou = _iou(pbox, d[:4])
                    if iou >= self.iou_thr or dist < limit:
                        cost[i, j] = 0.5 * (1 - iou) + 0.5 * min(dist / limit, 1.0)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < _BIG:
                    matched_t[i] = j
                    matched_d.add(j)
        for i, j in matched_t.items():
            t = self.tracks[i]
            t.set_box(dets[j, :4], float(dets[j, 4]), frame_idx)
            t.hits += 1
            t.misses = 0
            self._note(t)

        # --- re-association of unmatched detections (the only part that differs) ---
        unmatched = [j for j in range(nd) if j not in matched_d]
        dormant = [i for i in range(nt) if i not in matched_t and self.tracks[i].hits >= self.min_hits]
        picks = self._pick(unmatched, dets, dormant, frame_idx)
        for j in unmatched:
            d = dets[j]
            if j in picks:
                i = picks[j]
                t = self.tracks[i]
                t.set_box(d[:4], float(d[4]), frame_idx)
                t.hits += 1
                t.misses = 0
                self._note(t)
                matched_t[i] = j
                continue
            tid = self._new_id()
            if tid is None:
                continue
            tr = _Track(tid, d[:4], float(d[4]), frame_idx)
            self._hist[tid] = deque(maxlen=HIST)
            self._note(tr)
            self.tracks.append(tr)
            matched_t[len(self.tracks) - 1] = j

        out, keep = [], []
        for i, t in enumerate(self.tracks):
            if i in matched_t:
                if t.hits >= self.min_hits:
                    out.append((t.id, *map(float, t.box), t.conf))
                keep.append(t)
                continue
            t.misses += 1
            if t.hits < self.min_hits or t.misses > self.max_age:
                continue
            keep.append(t)
        self.tracks = keep
        return out


def make_tracker(method, k, max_drones=None, n_drones=None, cams=None):
    if method == "nid":
        return SimpleTracker(max_drones=n_drones)
    return ReassocTracker(mode=method, k=k, max_drones=max_drones, cams=cams)


# ---------------------------------------------------------------- calibration
def gt_gaps(gt):
    """Yield (t, err) for every gap in GT: ghost centre from the pre-gap track vs the true re-entry centre."""
    gt = np.asarray(gt, float)
    by_id = defaultdict(dict)
    for r in gt:
        by_id[int(r[1])][int(r[0])] = (r[2] + r[4] / 2, r[3] + r[5] / 2)
    for tid, fr in by_id.items():
        fl = sorted(fr)
        for a, b in zip(fl[:-1], fl[1:]):
            if b - a <= 1:
                continue
            pts = [(f, *fr[f]) for f in fl if f <= a][-HIST:]
            err = float(np.linalg.norm(np.array(fr[b]) - ghost_center(pts, b)))
            yield b - a, err


def calibrate(gt_list, quantile=0.9, r0=R0):
    """Fit k so that `quantile` of GT re-entries fall inside r(t) = r0 + k t. -> {k, coverage, n_gaps}."""
    pairs = []
    for gt in gt_list:
        pairs.extend(gt_gaps(gt))
    if not pairs:
        return {"k": 0.0, "coverage": None, "n_gaps": 0, "r0": r0}
    t = np.array([p[0] for p in pairs], float)
    e = np.array([p[1] for p in pairs], float)
    ki = np.maximum((e - r0) / t, 0.0)
    k = float(np.quantile(ki, quantile, method="higher"))
    cov = float(np.mean(e <= r0 + k * t + 1e-9))
    return {"k": k, "coverage": cov, "n_gaps": len(pairs), "r0": r0}


# ---------------------------------------------------------------- simulation
def simulate_dets(gt, rng, size_hw=(1080, 1920)):
    """GT -> {frame: (n,5) x1,y1,x2,y2,conf} with jitter, drops and false positives."""
    gt = np.asarray(gt, float)
    frames = sorted({int(f) for f in gt[:, 0]}) if len(gt) else []
    if not frames:
        return {}
    H = max(size_hw[0], float((gt[:, 3] + gt[:, 5]).max()))
    W = max(size_hw[1], float((gt[:, 2] + gt[:, 4]).max()))
    by_f = defaultdict(list)
    for r in gt:
        by_f[int(r[0])].append(r)
    out = {}
    for f in range(min(frames), max(frames) + 1):
        rows = []
        for r in by_f.get(f, []):
            if rng.random() < 0.05:
                continue
            w, h = r[4], r[5]
            size = float(np.sqrt(max(w * h, 1.0)))
            cx, cy = np.array([r[2] + w / 2, r[3] + h / 2]) + rng.normal(0, 0.03 * size, 2)
            w2, h2 = w * (1 + rng.normal(0, 0.05)), h * (1 + rng.normal(0, 0.05))
            rows.append([cx - w2 / 2, cy - h2 / 2, cx + w2 / 2, cy + h2 / 2, rng.uniform(0.5, 0.95)])
        for _ in range(rng.poisson(0.02)):
            s = rng.uniform(10, 40)
            x, y = rng.uniform(0, W - s), rng.uniform(0, H - s)
            rows.append([x, y, x + s, y + s, rng.uniform(0.5, 0.95)])
        out[f] = np.array(rows, float).reshape(-1, 5)
    return out


def run_clip(method, k, dets, n_drones, max_drones=None):
    tr = make_tracker(method, k, max_drones=max_drones, n_drones=n_drones)
    rows = []
    for f in sorted(dets):
        for tid, x1, y1, x2, y2, c in tr.update(dets[f], f):
            rows.append([f, tid, x1, y1, x2 - x1, y2 - y1, c])
    return np.array(rows, float).reshape(-1, 7)


# ---------------------------------------------------------------- experiment
def find_clips(roots):
    clips = []
    for root in roots:
        for d in sorted((Path(root) / "clips").glob("*")):
            gtp, cp = d / "gt.txt", d / "conditions.json"
            if not gtp.exists() or not cp.exists():
                continue
            gt = load_txt(gtp)
            if len(gt) == 0:
                continue
            n = int(json.loads(cp.read_text(encoding="utf-8")).get("n_drones", len(set(gt[:, 1]))))
            clips.append({"name": f"{Path(root).name}/{d.name}", "gt": gt, "n": n})
    return clips


def group_of(n):
    return "2" if n <= 2 else ("3-4" if n <= 4 else "5+")


def aggregate(results):
    """results: list of per-clip score dicts -> summary."""
    if not results:
        return None
    gaps = sum(sum(b["n"] for b in r["recovery_by_gap"].values()) for r in results)
    rec = sum(sum(b["recovered"] for b in r["recovery_by_gap"].values()) for r in results)
    by = {}
    for name, _, _ in BUCKETS:
        n = sum(r["recovery_by_gap"][name]["n"] for r in results)
        c = sum(r["recovery_by_gap"][name]["recovered"] for r in results)
        by[name] = {"n": n, "recovered": c, "rate": c / n if n else None}
    return {"clips": len(results), "mean_idf1": float(np.mean([r["idf1"] for r in results])),
            "id_switches": int(sum(r["id_switches"] for r in results)), "gaps": gaps,
            "recovery_rate": rec / gaps if gaps else None, "recovery_by_gap": by}


def experiment(roots, seed=0, max_drones="auto", quantile=0.9):
    clips = find_clips(roots)
    if not clips:
        raise SystemExit("no clips with gt.txt + conditions.json found")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips))
    half = max(1, len(clips) // 2)
    calib_idx = set(order[:half].tolist())
    eval_idx = [i for i in range(len(clips)) if i not in calib_idx] or sorted(calib_idx)
    cal = calibrate([clips[i]["gt"] for i in sorted(calib_idx)], quantile)
    md = None if max_drones in (None, "auto") else int(max_drones)
    per = {m: [] for m in ("nearest", "nid", "ghost")}
    per_n = {m: [] for m in per}
    for i in eval_idx:
        c = clips[i]
        dets = simulate_dets(c["gt"], np.random.default_rng([seed, i]))
        for m in per:
            r = score(c["gt"], run_clip(m, cal["k"], dets, c["n"], md))
            per[m].append(r)
            per_n[m].append((c["n"], r))
    summary = {"all": {m: aggregate(v) for m, v in per.items()}}
    for g in ("2", "3-4", "5+"):
        summary[f"n_drones={g}"] = {m: aggregate([r for n, r in v if group_of(n) == g]) for m, v in per_n.items()}
    two = [r for n, r in per_n["nid"] if n == 2]
    summary["nid_N2_on_2drone_clips"] = aggregate(two)
    return {"seed": seed, "max_drones": max_drones, "quantile": quantile, "calibration": cal,
            "calib_clips": [clips[i]["name"] for i in sorted(calib_idx)],
            "eval_clips": [clips[i]["name"] for i in eval_idx], "summary": summary}


def _fmt(v, pct=False):
    if v is None:
        return "-"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def _table(block):
    names = [n for n, _, _ in BUCKETS]
    lines = ["| method | clips | mean IDF1 | ID switches | recovery (all) | " + " | ".join(names) + " |",
             "|---|---|---|---|---|" + "---|" * len(names)]
    for m, a in block.items():
        if a is None:
            lines.append(f"| {m} | 0 | - | - | - | " + " | ".join("-" for _ in names) + " |")
            continue
        cells = [f"{_fmt(a['recovery_by_gap'][n]['rate'], True)} ({a['recovery_by_gap'][n]['recovered']}/{a['recovery_by_gap'][n]['n']})"
                 for n in names]
        lines.append(f"| {m} | {a['clips']} | {a['mean_idf1']:.3f} | {a['id_switches']} | "
                     f"{_fmt(a['recovery_rate'], True)} ({sum(b['recovered'] for b in a['recovery_by_gap'].values())}/{a['gaps']}) | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def to_markdown(res):
    cal = res["calibration"]
    s = res["summary"]
    out = ["# Ghost re-association experiment", "",
           f"Detections simulated from GT (jitter 3 %, size 5 %, 5 % drops, 0.02 FP/frame). seed={res['seed']}, "
           f"max_drones (nearest, ghost) = {res['max_drones']}.",
           "The `nid` method uses N = the clip's `n_drones` from conditions.json (not the --max-drones value).",
           f"Calibration clips: {len(res['calib_clips'])}, evaluation clips: {len(res['eval_clips'])} (split by clip).",
           f"Fitted k = {cal['k']:.3f} px/frame (r0 = {cal['r0']:.0f} px), coverage on calibration gaps = "
           f"{_fmt(cal['coverage'], True)} for quantile {res['quantile']} ({cal['n_gaps']} gaps).", "",
           "## All evaluation clips", "", _table(s["all"])]
    for g in ("2", "3-4", "5+"):
        out += ["", f"## n_drones = {g}", "", _table(s[f"n_drones={g}"])]
    out += ["", "## nid with N=2 on 2-drone clips only", "", _table({"nid(N=2)": s["nid_N2_on_2drone_clips"]}), ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="nearest vs N-ID vs ghost re-association on simulated detections")
    ap.add_argument("--clips-root", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-drones", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quantile", type=float, default=0.9)
    a = ap.parse_args(argv)
    res = experiment(a.clips_root, a.seed, a.max_drones, a.quantile)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ghost_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "ghost_results.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return res


if __name__ == "__main__":
    main()
