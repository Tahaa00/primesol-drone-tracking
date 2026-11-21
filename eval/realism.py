"""Realism benchmark: do synthetic drone clips look like the real ones?

python -m eval.realism --real CLIPDIR [CLIPDIR ...] --synth SYNTH_ROOT --out OUTDIR

Real clip dir: video.mp4 + gt/gt.txt. Synthetic: SYNTH_ROOT/clips/<name>/clip.mp4 + gt.txt.
GT rows: frame,id,left,top,width,height,... (frames from 1).

(a) distribution stats real vs synth (KS), (c) real-vs-fake crop classifier
(tiny CNN + logistic-regression baseline). CPU only, OpenCV-only plots.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from scipy import stats as sps

CROP_SIZE = 32
CROP_GROW = 1.5
STAT_NAMES = ["box_width", "speed", "gap_len", "frame_cover",
              "contrast", "ring_brightness", "sharpness"]


# ---------------------------------------------------------------- GT stats
def load_gt(path) -> np.ndarray:
    """Return float array (n, 6): frame,id,left,top,width,height."""
    rows = []
    for line in Path(path).read_text().splitlines():
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        try:
            rows.append([float(v) for v in p[:6]])
        except ValueError:
            continue
    return np.array(rows, dtype=np.float64).reshape(-1, 6)


def speeds(gt: np.ndarray) -> np.ndarray:
    """Centre displacement (px/frame) of the same id in consecutive frames."""
    out = []
    for tid in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == tid]
        r = r[np.argsort(r[:, 0])]
        cx = r[:, 2] + r[:, 4] / 2
        cy = r[:, 3] + r[:, 5] / 2
        ok = np.diff(r[:, 0]) == 1
        d = np.hypot(np.diff(cx), np.diff(cy))
        out.extend(d[ok].tolist())
    return np.array(out, dtype=np.float64)


def gap_lengths(gt: np.ndarray) -> np.ndarray:
    """Lengths of runs of missing frames of an id between two present frames."""
    out = []
    for tid in np.unique(gt[:, 1]):
        f = np.sort(gt[gt[:, 1] == tid][:, 0])
        d = np.diff(f) - 1
        out.extend(d[d > 0].tolist())
    return np.array(out, dtype=np.float64)


def frame_cover(gt: np.ndarray, n_frames: int) -> float:
    return float(len(np.unique(gt[:, 0])) / max(n_frames, 1))


def pct(a, q) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    return float(np.percentile(a, q)) if len(a) else None


# ------------------------------------------------------------ image stats
def _clip_box(x, y, w, h, W, H):
    x0, y0 = max(int(round(x)), 0), max(int(round(y)), 0)
    x1, y1 = min(int(round(x + w)), W), min(int(round(y + h)), H)
    return x0, y0, x1, y1


def box_image_stats(gray: np.ndarray, box) -> dict | None:
    """contrast, ring brightness, sharpness for one box on a gray image."""
    H, W = gray.shape
    x, y, w, h = box
    x0, y0, x1, y1 = _clip_box(x, y, w, h, W, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    X0, Y0, X1, Y1 = _clip_box(x - 0.5 * w, y - 0.5 * h, 2 * w, 2 * h, W, H)
    inner = gray[y0:y1, x0:x1].astype(np.float64)
    outer = gray[Y0:Y1, X0:X1].astype(np.float64)
    ring_n = outer.size - inner.size
    if ring_n <= 0:
        return None
    ring_mean = (outer.sum() - inner.sum()) / ring_n
    contrast = abs(inner.mean() - ring_mean) / max(ring_mean, 1.0)
    sharp = float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())
    return {"contrast": float(contrast), "ring_brightness": float(ring_mean),
            "sharpness": sharp}


def make_crop(img_bgr: np.ndarray, box) -> np.ndarray | None:
    """Box grown by 50 %, resized to 32x32 RGB uint8."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * CROP_GROW  # square crop keeps aspect, avoids distortion bias
    x0, y0, x1, y1 = _clip_box(cx - s / 2, cy - s / 2, s, s, W, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    c = cv2.resize(img_bgr[y0:y1, x0:x1], (CROP_SIZE, CROP_SIZE),
                   interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def sample_clip(video: Path, gt: np.ndarray, n: int, rng: random.Random):
    """Sample up to n GT boxes of a clip; return list of dicts (stats + crop)."""
    if len(gt) == 0:
        return []
    idx = list(range(len(gt)))
    rng.shuffle(idx)
    idx = sorted(idx[:n], key=lambda i: gt[i, 0])
    cap = cv2.VideoCapture(str(video))
    nf = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    out, cur, img = [], -1, None
    by_frame: dict[int, list[int]] = {}
    for i in idx:
        by_frame.setdefault(int(gt[i, 0]), []).append(i)
    for fr in sorted(by_frame):
        pos = fr - 1
        if pos == cur + 1 or (cur >= 0 and 0 < pos - cur < 25):
            ok = True
            while cur < pos - 1 and ok:
                ok = cap.grab()
                cur += 1
            ok, img = cap.read()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, img = cap.read()
        cur = pos
        if not ok or img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for i in by_frame[fr]:
            box = tuple(gt[i, 2:6])
            st = box_image_stats(gray, box)
            crop = make_crop(img, box)
            if st is None or crop is None:
                continue
            g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float64)
            st.update(crop=crop, width=float(box[2]), t=fr / nf,
                      luma=float(g.mean()), std=float(g.std()))
            out.append(st)
    cap.release()
    return out


def n_frames_of(video: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


# --------------------------------------------------------------- metrics
def auc_ranks(scores, labels) -> float:
    """ROC-AUC via Mann-Whitney ranks (labels 1 = positive)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = sps.rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logreg(X, y, iters=500, lr=0.1, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return lambda Xn: 1 / (1 + np.exp(-(((Xn - mu) / sd) @ w + b)))


def eval_scores(scores, y) -> dict:
    pred = (np.asarray(scores) >= 0.5).astype(int)
    return {"accuracy": float((pred == y).mean()), "auc": auc_ranks(scores, y),
            "n_test": int(len(y))}


SPLIT = {"mode": "auto"}  # auto | clip | time (set from --split)


def split_samples(samples_by_clip: dict, rng: random.Random):
    """Return (train, test, mode). By clip if >=3 clips (or --split clip), else by time (70 %)."""
    names = sorted(samples_by_clip)
    if SPLIT["mode"] == "clip" or (SPLIT["mode"] == "auto" and len(names) >= 3):
        rng.shuffle(names)
        nt = max(1, round(0.3 * len(names)))
        te = set(names[:nt])
        tr = [s for c in names if c not in te for s in samples_by_clip[c]]
        ts = [s for c in names if c in te for s in samples_by_clip[c]]
        return tr, ts, "by_clip"
    allv = [s for c in names for s in samples_by_clip[c]]
    return ([s for s in allv if s["t"] < 0.7], [s for s in allv if s["t"] >= 0.7],
            "by_time_within_clip")


def balance(a: list, b: list, rng: random.Random):
    n = min(len(a), len(b))
    return rng.sample(a, n), rng.sample(b, n)


def train_cnn(Xtr, ytr, Xte, yte, epochs=8, seed=0):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 1))
    n_params = sum(p.numel() for p in net.parameters())
    f = lambda X: torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    xt, xe = f(Xtr), f(Xte)
    yt = torch.tensor(ytr, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            x = xt[b]
            if torch.rand(1) < 0.5:
                x = x.flip(3)
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            opt.zero_grad()
            lossf(net(x).squeeze(1), yt[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(xe).squeeze(1)).numpy()
    return p, n_params


# ----------------------------------------------------------------- plots
def draw_hist(a, b, name, path, bins=40, size=(720, 420)):
    a, b = np.asarray(a, float), np.asarray(b, float)
    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    both = np.concatenate([a, b]) if len(a) + len(b) else np.array([0.0, 1.0])
    lo, hi = np.percentile(both, 1), np.percentile(both, 99)
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    ha = np.histogram(np.clip(a, lo, hi), edges)[0] / max(len(a), 1)
    hb = np.histogram(np.clip(b, lo, hi), edges)[0] / max(len(b), 1)
    top = max(ha.max(initial=0), hb.max(initial=0), 1e-9)
    L, R, T, B = 50, W - 15, 50, H - 40
    bw = (R - L) / bins
    for h, col in ((ha, (200, 120, 30)), (hb, (40, 40, 220))):
        pts = [(int(L + (i + 0.5) * bw), int(B - (v / top) * (B - T)))
               for i, v in enumerate(h)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, 2, cv2.LINE_AA)
    cv2.rectangle(img, (L, T), (R, B), (0, 0, 0), 1)
    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, name, (L, 22), f, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"real (n={len(a)})", (L + 220, 22), f, 0.5, (200, 120, 30), 1, cv2.LINE_AA)
    cv2.putText(img, f"synth (n={len(b)})", (L + 380, 22), f, 0.5, (40, 40, 220), 1, cv2.LINE_AA)
    cv2.putText(img, f"{lo:.3g}", (L, H - 15), f, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"{hi:.3g}", (R - 50, H - 15), f, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


# ------------------------------------------------------------------ main
def find_clips(real_dirs, synth_root, max_synth):
    real = []
    for d in real_dirs:
        d = Path(d)
        real.append((d.name, d / "video.mp4", d / "gt" / "gt.txt"))
    synth = []
    for d in sorted((Path(synth_root) / "clips").iterdir()):
        if (d / "clip.mp4").exists() and (d / "gt.txt").exists():
            synth.append((d.name, d / "clip.mp4", d / "gt.txt"))
    return real, synth[:max_synth]


def side_stats(clips, rng, n_samples=1500):
    """Pooled GT stats + sampled image samples per clip."""
    gts = {n: load_gt(g) for n, _, g in clips}
    pooled = {k: [] for k in ("box_width", "speed", "gap_len")}
    cover_frames = total_frames = 0
    for n, v, _ in clips:
        g = gts[n]
        pooled["box_width"].extend(g[:, 4].tolist())
        pooled["speed"].extend(speeds(g).tolist())
        pooled["gap_len"].extend(gap_lengths(g).tolist())
        nf = n_frames_of(v)
        cover_frames += len(np.unique(g[:, 0]))
        total_frames += nf
    total_rows = sum(len(g) for g in gts.values())
    by_clip = {}
    for n, v, _ in clips:
        q = max(1, int(round(n_samples * len(gts[n]) / max(total_rows, 1))))
        by_clip[n] = sample_clip(v, gts[n], q, rng)
    return pooled, cover_frames / max(total_frames, 1), by_clip


def fmt(v):
    return "-" if v is None else f"{v:.3g}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-synth-clips", type=int, default=40)
    ap.add_argument("--split", choices=["auto", "clip", "time"], default="auto",
                    help="classifier train/test split; 'time' = first 70 %% of each clip trains (use with few real clips)")
    a = ap.parse_args(argv)
    SPLIT["mode"] = a.split
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    real_c, synth_c = find_clips(a.real, a.synth, a.max_synth_clips)
    print(f"real clips {len(real_c)}, synth clips {len(synth_c)}", flush=True)
    rp, rcov, rby = side_stats(real_c, rng)
    sp, scov, sby = side_stats(synth_c, rng)

    def flat(by):
        return [s for c in by.values() for s in c]
    rs, ss = flat(rby), flat(sby)
    rs400 = rng.sample(rs, min(400, len(rs)))
    ss400 = rng.sample(ss, min(400, len(ss)))
    series = {
        "box_width": (rp["box_width"], sp["box_width"]),
        "speed": (rp["speed"], sp["speed"]),
        "gap_len": (rp["gap_len"], sp["gap_len"]),
        "contrast": ([s["contrast"] for s in rs400], [s["contrast"] for s in ss400]),
        "ring_brightness": ([s["ring_brightness"] for s in rs400],
                            [s["ring_brightness"] for s in ss400]),
        "sharpness": ([s["sharpness"] for s in rs400], [s["sharpness"] for s in ss400]),
    }
    res = {"stats": {}, "frame_cover": {"real": rcov, "synth": scov,
                                        "diff": abs(rcov - scov)}}
    for k, (x, y) in series.items():
        ks = float(sps.ks_2samp(x, y).statistic) if len(x) and len(y) else None
        res["stats"][k] = {"n_real": len(x), "n_synth": len(y),
                           "real": {q: pct(x, q) for q in (10, 50, 90)},
                           "synth": {q: pct(y, q) for q in (10, 50, 90)}, "ks": ks}
        draw_hist(x, y, k, out / f"hist_{k}.png")

    # (c) classifier
    rtr, rte, rmode = split_samples(rby, rng)
    stm, ste, smode = split_samples(sby, rng)
    tr_r, tr_s = balance(rtr, stm, rng)
    te_r, te_s = balance(rte, ste, rng)
    clf = {"split_real": rmode, "split_synth": smode,
           "n_train_per_class": len(tr_r), "n_test_per_class": len(te_r)}
    if min(len(tr_r), len(te_r)) >= 5:
        stack = lambda r, s: (np.stack([x["crop"] for x in r + s]),
                              np.array([0] * len(r) + [1] * len(s)))
        Xtr, ytr = stack(tr_r, tr_s)
        Xte, yte = stack(te_r, te_s)
        p, npar = train_cnn(Xtr, ytr, Xte, yte)
        clf["cnn"] = dict(eval_scores(p, yte), params=npar, epochs=8)
        feat = lambda r, s: np.array([[x["luma"], x["std"], x["width"]] for x in r + s])
        model = fit_logreg(feat(tr_r, tr_s), ytr.astype(float))
        clf["logreg_baseline"] = eval_scores(model(feat(te_r, te_s)), yte)
        clf["logreg_baseline"]["features"] = ["crop_mean_luma", "crop_std", "box_width"]
    else:
        clf["error"] = "too few samples"
    res["classifier"] = clf
    res["meta"] = {"real_clips": len(real_c), "synth_clips": len(synth_c),
                   "image_samples_real": len(rs), "image_samples_synth": len(ss)}
    (out / "realism.json").write_text(json.dumps(res, indent=2))

    md = ["# Realism: real vs synthetic", "",
          f"Real clips {len(real_c)}, synthetic clips {len(synth_c)}. KS: 0 = identical, 1 = disjoint.", "",
          "| stat | n real/synth | real p10/p50/p90 | synth p10/p50/p90 | KS |",
          "|---|---|---|---|---|"]
    for k, v in res["stats"].items():
        md.append(f"| {k} | {v['n_real']}/{v['n_synth']} | "
                  f"{'/'.join(fmt(v['real'][q]) for q in (10, 50, 90))} | "
                  f"{'/'.join(fmt(v['synth'][q]) for q in (10, 50, 90))} | {fmt(v['ks'])} |")
    md.append(f"| frames with >=1 box | - | {rcov:.3f} | {scov:.3f} | diff {abs(rcov - scov):.3f} |")
    md += ["", "## Real-vs-fake crop classifier (50 % = indistinguishable)",
           f"Split: real {rmode}, synth {smode}; train {clf['n_train_per_class']}/class, "
           f"test {clf['n_test_per_class']}/class.", "",
           "| model | test accuracy | ROC-AUC |", "|---|---|---|"]
    for key, label in (("cnn", "tiny CNN"), ("logreg_baseline", "logreg (luma, std, width)")):
        if key in clf:
            md.append(f"| {label} | {clf[key]['accuracy']:.3f} | {clf[key]['auc']:.3f} |")
    (out / "realism.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
