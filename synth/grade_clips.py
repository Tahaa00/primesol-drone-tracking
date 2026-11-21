"""Grade synthetic drone clips against the real practice clips.

    python -m synth.grade_clips RUN_DIR [RUN_DIR ...] --real REAL_DIR [REAL_DIR ...]
                                --weights best.pt --out OUT_DIR [--device 0]

Every score is 0-100. We measure the same numbers on the real clips and on your
synthetic clips; a clip gets 100 when its number equals the real MEDIAN and
loses points for every "real spread" (IQR) it is away from it:

    score = 100 * exp(-0.5 * (z / 1.5)^2),  z = |x - real_median| / (real_IQR / 1.349)

Real clips are graded leave-one-clip-out (their own crops are not in their own
reference), so the real scores are an honest calibration proof.

Sub-scores: looks_real (incl. box size vs real), clean_edges, light_match,
difficulty (bell centred on the real clips' measured detector confidence),
motion_consistency, plausible_flight, background (black borders, detector hits
on unlabelled background), tracker_stress (the last is "how hard", 100 = as hard
as the hardest real clip). Scene metadata also gives occlusion_realism and
projection_consistency (a diagnostic). Totals: training_value, tracker_stress_value.
DINOv2 needs a download: not used. looks_real uses HOG + colour + gradient
descriptors and the distance to the nearest real drone crops instead.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SUBS = ["looks_real", "clean_edges", "light_match", "difficulty",
        "motion_consistency", "plausible_flight", "background", "tracker_stress",
        "occlusion_realism", "projection_consistency"]
SCENE_SUBS = ("occlusion_realism", "projection_consistency")
TRAIN_W = {"looks_real": .25, "clean_edges": .15, "light_match": .15,
           "motion_consistency": .15, "plausible_flight": .10, "difficulty": .20,
           "background": .10, "occlusion_realism": .10}  # available weights are normalised by their sum
DIFF_WIDTH = 0.25   # width of the difficulty bell in detector confidence
MIN_CAM_RESP = 0.1  # phase-correlation response below this = camera shift not trusted (real clips: p10 >= 0.39)
STRESS_W = {"tracker_stress": .5, "difficulty": .3, "motion_consistency": .2}
MAX_CROPS, MAX_FLOW, MAX_DET = 60, 24, 40
STRESS_FLOORS = {"crossings": 2.0, "shake": 2.0, "lowc": 0.3, "exits": 2.0}


# ----------------------------------------------------------------- scoring
def score_vs_ref(x, ref, side="both", floor=1e-3):
    """100 at the reference median, falling by reference IQRs (see module doc)."""
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0 or not np.isfinite(x):
        return float("nan")
    q1, med, q3 = np.percentile(ref, [25, 50, 75])
    sig = max((q3 - q1) / 1.349, floor)
    z = (x - med) / sig
    if side == "high":
        z = max(z, 0.0)
    elif side == "low":
        z = min(z, 0.0)
    return float(100.0 * math.exp(-0.5 * (z / 1.5) ** 2))


def zsign(x, ref, floor=1e-3):
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0 or not np.isfinite(x):
        return 0.0
    q1, med, q3 = np.percentile(ref, [25, 50, 75])
    return float((x - med) / max((q3 - q1) / 1.349, floor))


def nanmean(v):
    v = [a for a in v if a is not None and np.isfinite(a)]
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------- tracks etc.
def read_gt(path):
    tracks = {}
    for line in Path(path).read_text().splitlines():
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        try:
            f, i = int(float(p[0])), int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
        except ValueError:
            continue
        if w > 1 and h > 1:
            tracks.setdefault(i, []).append((f - 1, x, y, w, h))
    for t in tracks.values():
        t.sort()
    return tracks


def flight_units(tracks, cam, win=30):
    """Per-window rates (per 100 frame pairs) of position jumps, size jumps and
    acceleration outliers, after removing camera motion cam[f] (shift f-1 -> f)."""
    units, tot = [], {"pos": 0, "size": 0, "acc": 0, "pairs": 0}
    for tr in tracks.values():
        vs, pos, siz = [], [], []
        for a, b in zip(tr[:-1], tr[1:]):
            if b[0] - a[0] != 1:
                vs.append(None); pos.append(0); siz.append(0)
                continue
            s = cam[b[0]] if cam is not None and b[0] < len(cam) else (0.0, 0.0)
            ca = (a[1] + a[3] / 2, a[2] + a[4] / 2)
            cb = (b[1] + b[3] / 2, b[2] + b[4] / 2)
            v = (cb[0] - ca[0] - s[0], cb[1] - ca[1] - s[1])
            size = math.sqrt(a[3] * a[4])
            vs.append((v, size))
            pos.append(1 if math.hypot(*v) > 1.0 * size + 10 else 0)
            siz.append(1 if abs(math.log(max(b[3] * b[4], 1) / max(a[3] * a[4], 1))) / 2 > 0.35 else 0)
        acc = [0] * len(vs)
        for k in range(1, len(vs)):
            if vs[k] and vs[k - 1]:
                (v1, s1), (v0, _) = vs[k], vs[k - 1]
                if math.hypot(v1[0] - v0[0], v1[1] - v0[1]) > 0.6 * s1 + 8:
                    acc[k] = 1
        n = len(vs)
        tot["pos"] += sum(pos); tot["size"] += sum(siz); tot["acc"] += sum(acc); tot["pairs"] += n
        for s in range(0, max(n - 9, 1), win):
            sl = slice(s, s + win)
            m = len(vs[sl])
            if m < 10:
                continue
            units.append({"pos": 100.0 * sum(pos[sl]) / m, "size": 100.0 * sum(siz[sl]) / m,
                          "acc": 100.0 * sum(acc[sl]) / m})
    return units, tot


def drop_units(tracks, shape, win=30):
    """Dropped boxes: a 1-3 frame gap inside a track while the box is not at the border."""
    H, W = shape
    gaps, pairs = 0, 0
    units = []
    for tr in tracks.values():
        g = []
        for a, b in zip(tr[:-1], tr[1:]):
            d = b[0] - a[0]
            edge = lambda r: r[1] <= 2 or r[2] <= 2 or r[1] + r[3] >= W - 2 or r[2] + r[4] >= H - 2
            g.append(1 if 1 < d <= 4 and not edge(a) and not edge(b) else 0)
        gaps += sum(g); pairs += len(g)
        for s in range(0, max(len(g) - 9, 1), win):
            sl = g[s:s + win]
            if len(sl) >= 10:
                units.append(100.0 * sum(sl) / len(sl))
    return units, gaps


def stress_stats(tracks, cam, n_frames, fps, shape, lowc_share):
    H, W = shape
    minutes = max(n_frames / max(fps, 1.0) / 60.0, 1e-3)
    ids = sorted(tracks)
    byf = {}
    for i in ids:
        for (f, x, y, w, h) in tracks[i]:
            byf.setdefault(f, []).append((i, x, y, w, h))
    episodes = {}
    cross = 0
    for f in sorted(byf):
        cur = set()
        L = byf[f]
        for a in range(len(L)):
            for b in range(a + 1, len(L)):
                A, B = L[a], L[b]
                if A[1] < B[1] + B[3] and B[1] < A[1] + A[3] and A[2] < B[2] + B[4] and B[2] < A[2] + A[4]:
                    cur.add((A[0], B[0]))
        for k in cur:
            if episodes.get(k) != f - 1:
                cross += 1
            episodes[k] = f
    events = 0
    for i in ids:
        tr = tracks[i]
        edge = lambda r: r[1] <= 2 or r[2] <= 2 or r[1] + r[3] >= W - 2 or r[2] + r[4] >= H - 2
        if edge(tr[0]) and tr[0][0] > 0:
            events += 1
        if edge(tr[-1]) and tr[-1][0] < n_frames - 1:
            events += 1
        events += sum(1 for a, b in zip(tr[:-1], tr[1:]) if b[0] - a[0] >= 5)
    sh = [math.hypot(*c) for c in cam[1:]] if cam is not None and len(cam) > 1 else [0.0]
    return {"crossings": cross / minutes, "shake": float(np.sqrt(np.mean(np.square(sh)))),
            "lowc": lowc_share, "exits": events / minutes}


# ------------------------------------------------------------ scene model
def read_conditions(video):
    try:
        data = json.loads(Path(video).with_name("conditions.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def at_frame_edge(box, shape):
    _, x, y, w, h = box
    height, width = shape
    return x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2


def scene_metrics(conditions, tracks, n_frames, fps, shape):
    """Read per-drone scene metadata, keyed by GT ID or listed with an `id`.

    `hidden_intervals` use inclusive, 1-based `from_frame`/`to_frame` and
    `occluder_id`. Dense `visibility` and `z_m` arrays start at video frame 1.
    Visibility entries are fractions or records with `visible_fraction`,
    optional `occluder_id`, and optional `in_frame` (false for exits).
    Null samples are unknown. `z_m` is depth along the camera's optical axis.
    """
    drones = conditions.get("drones")
    if isinstance(drones, list):
        drones = {str(d.get("id")): d for d in drones if isinstance(d, dict)}
    if not isinstance(drones, dict):
        return {}

    measured = False
    partial_count = full_count = unexplained = longest = 0
    errors = []
    focal_px = conditions.get("focal_px") or 1663 * shape[1] / 1920   # scene mode writes the output focal length
    for drone_id, drone in drones.items():
        if not isinstance(drone, dict) or not drone_id.isdecimal():
            continue
        track = tracks.get(int(drone_id), [])
        intervals = drone.get("hidden_intervals")
        hidden = {}
        if isinstance(intervals, list):
            for interval in intervals:
                if not isinstance(interval, dict):
                    continue
                start, end = interval.get("from_frame"), interval.get("to_frame")
                if type(start) is not int or type(end) is not int or not 1 <= start <= end <= n_frames:
                    continue
                has_occluder = interval.get("occluder_id") is not None
                for frame in range(start - 1, end):
                    hidden[frame] = hidden.get(frame, False) or has_occluder

        visibility, attributed, outside = {}, set(), set()
        samples = drone.get("visibility")
        if isinstance(samples, list):
            for frame, sample in enumerate(samples[:n_frames]):
                if isinstance(sample, dict):
                    if sample.get("in_frame") is False:
                        outside.add(frame)
                        continue
                    if sample.get("occluder_id") is not None:
                        attributed.add(frame)
                    sample = sample.get("visible_fraction")
                if finite_number(sample) and 0 <= sample <= 1:
                    visibility[frame] = sample

        full = {f for f in hidden if f not in visibility or visibility[f] == 0} - outside
        full.update(f for f, v in visibility.items() if v == 0)
        partial_count += sum(0.2 <= v <= 0.8 for v in visibility.values())
        full_count += len(full)
        run, previous = 0, -2
        for frame in sorted(full):
            run = run + 1 if frame == previous + 1 else 1
            longest = max(longest, run)
            previous = frame

        if hidden or visibility or outside or intervals == []:
            measured = True
            # GT gaps can be partial occlusion below the label threshold. Use
            # them for attribution, but use metadata for full-hidden duration.
            gaps = set()
            for before, after in zip(track, track[1:]):
                if after[0] > before[0] + 1 and not any(at_frame_edge(b, shape) for b in (before, after)):
                    gaps.update(range(before[0] + 1, after[0]))
            explained = attributed | {f for f, listed in hidden.items() if listed}
            unexplained += len((full | gaps) - explained - outside)

        wingspan, depth = drone.get("wingspan_m"), drone.get("z_m")
        if not finite_number(wingspan) or wingspan <= 0 or not isinstance(depth, list):
            continue
        for box in track:
            frame, _, _, width, _ = box
            if frame < 0 or frame >= len(depth) or at_frame_edge(box, shape):
                continue
            if frame in hidden or frame in outside or visibility.get(frame, 1) < 1:
                continue  # GT boxes cover only the visible part of a drone
            z = depth[frame]
            if finite_number(z) and z > 0:
                expected = focal_px * wingspan / z
                if finite_number(expected) and expected > 0:
                    errors.append(abs(width - expected) / expected)

    result = {}
    if measured:
        result.update(full_hidden_s=longest / fps, unexplained_hidden_frames=unexplained)
        if partial_count + full_count:
            result["partial_share"] = partial_count / (partial_count + full_count)
    if errors:
        result["projection_error"] = float(np.median(errors))
    return result


# ------------------------------------------------------- per-crop features
def box_crop(frame, x, y, w, h, pad=2.0):
    H, W = frame.shape[:2]
    cx, cy = x + w / 2, y + h / 2
    hw, hh = max(w * pad / 2, 24), max(h * pad / 2, 24)
    x0, y0 = int(max(0, round(cx - hw))), int(max(0, round(cy - hh)))
    x1, y1 = int(min(W, round(cx + hw))), int(min(H, round(cy + hh)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    bx0, by0 = int(max(x, 0) - x0), int(max(y, 0) - y0)
    bx1, by1 = int(min(x + w, W) - x0), int(min(y + h, H) - y0)
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return None
    return frame[y0:y1, x0:x1].copy(), (bx0, by0, bx1 - bx0, by1 - by0)


def segment(crop, box):
    """Drone mask inside the box: drone-side polarity, Otsu on distance to the
    background median taken outside the box. None when it does not work."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bx, by, bw, bh = box
    out = np.ones(g.shape, bool)
    out[by:by + bh, bx:bx + bw] = False
    if out.sum() < 20:
        return None
    bg = float(np.median(g[out]))
    inner = g[by + bh // 4: by + bh - bh // 4, bx + bw // 4: bx + bw - bw // 4]
    if inner.size == 0:
        return None
    cen = float(np.median(inner)) - bg
    if abs(cen) >= 8:
        d = np.sign(cen) * (g - bg)
    else:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        bgl = np.median(lab[out], axis=0)
        d = np.linalg.norm(lab - bgl, axis=2)
    d = np.clip(d, 0, 255).astype(np.uint8)
    roi = d[by:by + bh, bx:bx + bw]
    thr, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if thr < 6:
        return None
    m = np.zeros(g.shape, np.uint8)
    m[by:by + bh, bx:bx + bw] = (roi > thr).astype(np.uint8)
    n, lab_im, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = lab_im == k
    frac = mask.sum() / float(bw * bh)
    if frac < 0.03 or frac > 0.9:
        return None
    return mask


def edge_features(crop, box):
    """halo_t: ring just outside the mask relative to far background, in units of
    (drone - background); about 0..0.5 for natural soft edges, negative for a halo of
    opposite polarity. sharp: edge gradient / contrast. fringe: colour step of the ring."""
    mask = segment(crop, box)
    if mask is None:
        return None
    bw, bh = box[2], box[3]
    k = int(np.clip(round(0.05 * min(bw, bh)), 1, 4))
    m8 = mask.astype(np.uint8)
    ker = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dil = cv2.dilate(m8, ker(k)).astype(bool)
    ero = cv2.erode(m8, ker(k)).astype(bool)
    ring = dil & ~mask
    band = dil & ~ero
    far = cv2.dilate(m8, ker(4 * k)).astype(bool) & ~cv2.dilate(m8, ker(2 * k)).astype(bool)
    if ring.sum() < 6 or far.sum() < 6 or ero.sum() < 4:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = float(g[ero].mean() - g[far].mean())
    if abs(contrast) < 8:
        return None
    halo = float((g[ring].mean() - g[far].mean()) / contrast)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sharp = float(np.hypot(gx, gy)[band].mean() / (abs(contrast) + 5.0))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    mi, mf, mr = (lab[ero].mean(0), lab[far].mean(0), lab[ring].mean(0))
    fringe = float(np.linalg.norm(mr - mf) / (np.linalg.norm(mi - mf) + 3.0))
    return {"halo": float(np.clip(halo, -3, 3)), "sharp": sharp, "fringe": min(fringe, 3.0),
            "mask": mask, "contrast": abs(contrast), "pol": 1.0 if contrast > 0 else -1.0}


def light_features(crop, box, edge):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bx, by, bw, bh = box
    inner = g[by:by + bh, bx:bx + bw]
    out = np.ones(g.shape, bool)
    out[by:by + bh, bx:bx + bw] = False
    contrast = edge["contrast"] if edge else abs(float(np.median(inner[bh // 4:bh - bh // 4, bw // 4:bw - bw // 4])
                                                        - np.median(g[out]))) if out.sum() else 0.0
    lap = cv2.Laplacian(inner, cv2.CV_32F)
    return {"contrast": math.log1p(contrast), "bright": math.log1p(float(inner.mean())),
            "sharp": math.log1p(float(lap.var())), "size": math.sqrt(bw * bh)}


def hog48(g):
    """Small HOG for a 48x48 gray patch (6x6 cells of 8 px, 9 unsigned bins, 2x2-cell block norm).
    Own numpy version because OpenCV 5 has no HOGDescriptor."""
    gf = g.astype(np.float32)
    gx, gy = cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    b0 = np.minimum(ang.astype(int), 8)
    cells = np.zeros((6, 6, 9), np.float32)
    for k in range(9):
        m = np.where(b0 == k, mag, 0).reshape(6, 8, 6, 8).sum((1, 3))
        cells[:, :, k] = m
    out = []
    for i in range(5):
        for j in range(5):
            v = cells[i:i + 2, j:j + 2].ravel()
            out.append(v / (np.linalg.norm(v) + 1e-3 * 255))
    return np.concatenate(out)


def descriptor(crop, box):
    """HOG (48x48) + HSV moments + gradient histogram; 3 groups, each unit-weighted later."""
    bx, by, bw, bh = box
    c = crop[by:by + bh, bx:bx + bw]
    g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
    hog = hog48(g)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32) / 255.0
    col = np.concatenate([hsv.mean(0), hsv.std(0)])
    gf = g.astype(np.float32)
    mag = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1)) / (gf.std() + 5.0)
    gh = np.histogram(np.clip(mag, 0, 8), bins=8, range=(0, 8))[0] / mag.size
    return hog, col, gh


def flow_error(g0, g1, box_t, box_t1):
    """|flow inside the box - box displacement| / box size on a window around the box."""
    x, y, w, h = box_t
    H, W = g0.shape
    cx, cy = x + w / 2, y + h / 2
    half = max(1.5 * max(w, h), 40)
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(W, cx + half)), int(min(H, cy + half))
    a, b = g0[y0:y1, x0:x1], g1[y0:y1, x0:x1]
    if a.shape[0] < 32 or a.shape[1] < 32 or min(w, h) < 12:
        return None
    fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    ix0, iy0 = int(max(x, 0) - x0 + 0.15 * w), int(max(y, 0) - y0 + 0.15 * h)
    ix1, iy1 = int(min(x + w, W) - x0 - 0.15 * w), int(min(y + h, H) - y0 - 0.15 * h)
    if ix1 - ix0 < 3 or iy1 - iy0 < 3:
        return None
    f_in = np.median(fl[iy0:iy1, ix0:ix1].reshape(-1, 2), axis=0)
    d = ((box_t1[0] + box_t1[2] / 2) - cx, (box_t1[1] + box_t1[3] / 2) - cy)
    return float(math.hypot(f_in[0] - d[0], f_in[1] - d[1]) / math.sqrt(w * h))


def border_black_share(small):
    """Share of the frame's outer edge that is black while the picture 3 px further in
    (320 px wide frame) is not: a warped background that ran out of image."""
    e = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    i = np.concatenate([small[3], small[-4], small[:, 3], small[:, -4]])
    return float(np.mean((e < 10) & (i > 40)))


def pick_device(device):
    """Fall back to the CPU when torch has no CUDA (device "0" would crash)."""
    if str(device).lower() == "cpu":
        return "cpu"
    try:
        import torch
        return device if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------- clip analysis
_MODEL = {}


def load_model(weights):
    if weights not in _MODEL:
        from ultralytics import YOLO  # lazy: heavy, optional
        _MODEL[weights] = YOLO(weights)
    return _MODEL[weights]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def detector_stats(frames, weights, device):
    """frames: list of (img_scaled, scale, gt_boxes). Returns recall, mean conf, fp/frame."""
    model = load_model(weights)
    confs, fps_, bg_, nfr = [], 0, 0, 0
    for s in range(0, len(frames), 8):
        batch = frames[s:s + 8]
        res = model.predict([b[0] for b in batch], imgsz=960, conf=0.1, device=device, verbose=False)
        for (img, sc, gts), r in zip(batch, res):
            dets = [(*(v / sc for v in bx), float(c)) for bx, c in
                    zip(r.boxes.xywh.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())]
            dets = [((d[0] - d[2] / 2), (d[1] - d[3] / 2), d[2], d[3], d[4]) for d in dets]
            used = set()
            for g in gts:
                best, bj = 0.0, -1
                for j, d in enumerate(dets):
                    v = iou(g, d[:4])
                    if v > best:
                        best, bj = v, j
                if best >= 0.3:
                    confs.append(dets[bj][4]); used.add(bj)
                else:
                    confs.append(0.0)
            fps_ += len(dets) - len(used); nfr += 1
            bg_ += sum(1 for d in dets if all(iou(g, d[:4]) < 0.05 for g in gts))
    if not confs:
        return None
    return {"recall": float(np.mean([c > 0 for c in confs])), "mean_conf": float(np.mean(confs)),
            "fp_per_frame": fps_ / max(nfr, 1), "bg_det_per_frame": bg_ / max(nfr, 1)}


def analyze_clip(video, gt, weights=None, device="0", seed=0):
    tracks = read_gt(gt)
    if not tracks:
        raise ValueError(f"no gt boxes in {gt}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_gt = max(r[0] for t in tracks.values() for r in t) + 1
    n_frames = max(n_frames, last_gt) if n_frames > 0 else last_gt
    rng = np.random.RandomState(seed)
    rows = sorted((r[0], i, r[1:]) for i, t in tracks.items() for r in t)
    pick = lambda lst, n: [lst[j] for j in sorted(rng.choice(len(lst), min(n, len(lst)), replace=False))]
    crop_rows = pick(rows, MAX_CROPS)
    nxt = {(i, r[0]): r for i, t in tracks.items() for r in t}
    flow_cand = [r for r in rows if (r[1], r[0] + 1) in nxt]
    flow_rows = pick(flow_cand, MAX_FLOW) if flow_cand else []
    gt_frames = sorted({r[0] for r in rows})
    det_frames = {gt_frames[int(j)] for j in np.linspace(0, len(gt_frames) - 1, min(MAX_DET, len(gt_frames)))} if weights else set()
    need = {r[0] for r in crop_rows} | {r[0] for r in flow_rows} | {r[0] + 1 for r in flow_rows} | det_frames
    byf_rows = {}
    for r in crop_rows:
        byf_rows.setdefault(r[0], []).append(r)
    flow_by = {}
    for r in flow_rows:
        flow_by.setdefault(r[0], []).append(r)
    boxes_at = {}
    for i, t in tracks.items():
        for r in t:
            boxes_at.setdefault(r[0], []).append(r[1:])

    crops, flow_errs, det_in = [], [], []
    cam = [(0.0, 0.0)]
    borders = []
    prev_small = None
    prev_gray = None
    shape = None
    f = 0
    win = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if shape is None:
            shape = fr.shape[:2]
            sc = 320.0 / shape[1]
        small = cv2.cvtColor(cv2.resize(fr, (320, max(int(shape[0] * sc), 8)), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY).astype(np.float32)
        if win is None or win.shape != small.shape:
            win = cv2.createHanningWindow((small.shape[1], small.shape[0]), cv2.CV_32F)
        if prev_small is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev_small, small, win)
            # weak peak = garbage shift (seen: 462 px on a synthetic clip): keep the last trusted one
            cam.append((dx / sc, dy / sc) if resp >= MIN_CAM_RESP else cam[-1])
        prev_small = small
        if small.shape[0] >= 8:
            borders.append(border_black_share(small))
        gray = None
        if f in need:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            for (_, i, b) in byf_rows.get(f, []):
                bc = box_crop(fr, *b)
                if bc:
                    crops.append({"crop": bc[0], "box": bc[1], "gt": b, "frame": f, "id": i})
            if f in det_frames:
                s = min(1.0, 960.0 / max(shape))
                det_in.append((cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else fr.copy(),
                               s, boxes_at.get(f, [])))
        if prev_gray is not None and (f - 1) in flow_by:
            for (_, i, b) in flow_by[f - 1]:
                e = flow_error(prev_gray, gray if gray is not None else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                               b, nxt[(i, f)][1:])
                if e is not None:
                    flow_errs.append(e)
        prev_gray = gray if f in need else None
        f += 1
    cap.release()
    if shape is None:
        raise ValueError(f"no frames in {video}")
    n_frames = max(n_frames, f)
    cam_arr = cam + [(0.0, 0.0)] * max(0, n_frames - len(cam))

    edges, lights, descs = [], [], []
    for c in crops:
        e = edge_features(c["crop"], c["box"])
        c["edge"] = e
        edges.append(None if e is None else {k: e[k] for k in ("halo", "sharp", "fringe", "pol")})
        lights.append(light_features(c["crop"], c["box"], e))
        descs.append(descriptor(c["crop"], c["box"]))
    fu, ftot = flight_units(tracks, cam_arr)
    du, dgaps = drop_units(tracks, shape)
    det = detector_stats(det_in, weights, device) if (weights and det_in) else None
    diag = math.sqrt(shape[0] * shape[1])
    rel = [math.sqrt(r[3] * r[4]) / diag for t in tracks.values() for r in t]
    return {"rel_sizes": rel, "border": float(np.mean(borders)) if borders else 0.0, "tracks": tracks, "crops": crops, "edges": edges, "lights": lights, "descs": descs,
            "flow": flow_errs, "flight_units": fu, "flight_tot": ftot, "drop_units": du, "drop_n": dgaps,
            "det": det, "cam": cam_arr, "n_frames": n_frames, "fps": fps, "shape": shape,
            "scene": scene_metrics(read_conditions(video), tracks, n_frames, fps, shape)}


# ----------------------------------------------------------------- grading
def build_reference(real):
    """real: dict name -> analysis. Pooled per-crop values + descriptor stats."""
    ref = {"edge": {"halo": [], "sharp": [], "fringe": []}, "light": [], "flow": [], "fu": {"pos": [], "size": [], "acc": []},
           "drop": [], "contrast": []}
    for a in real.values():
        for e in a["edges"]:
            if e:
                for k in ref["edge"]:
                    ref["edge"][k].append(e[k])
        ref["light"].extend(a["lights"])
        ref["flow"].extend(a["flow"])
        for u in a["flight_units"]:
            for k in ref["fu"]:
                ref["fu"][k].append(u[k])
        ref["drop"].extend(a["drop_units"])
        ref["contrast"].extend(np.expm1(l["contrast"]) for l in a["lights"])
    return ref


def desc_matrix(descs, stats=None):
    hog = np.array([d[0] for d in descs]); col = np.array([d[1] for d in descs]); gh = np.array([d[2] for d in descs])
    if stats is None:
        stats = [(x.mean(0), x.std(0) + 1e-3) for x in (hog, col, gh)]
    out = [((x - m) / s) / math.sqrt(x.shape[1]) for x, (m, s) in zip((hog, col, gh), stats)]
    return np.concatenate(out, axis=1), stats


def knn_dist(q, R, k=3):
    if len(R) == 0:
        return np.full(len(q), np.nan)
    d = np.linalg.norm(q[:, None, :] - R[None, :, :], axis=2)
    return np.sort(d, axis=1)[:, :min(k, d.shape[1])].mean(1)


def grade_clip(a, real, use_det=True, exclude=None):
    """Return (scores dict, reasons dict, raw dict). `exclude` = name of the real clip to leave out."""
    others = {n: r for n, r in real.items() if n != exclude}
    ref = build_reference(others)
    reasons, raw, sc = {}, {}, {}

    # 1 looks_real: kNN distance of descriptors to other real crops
    all_d = [d for r in others.values() for d in r["descs"]]
    if all_d and a["descs"]:
        _, stats = desc_matrix(all_d)  # only the reference clips: the left-out clip must not shape its own yardstick
        R, _ = desc_matrix(all_d, stats)
        Q, _ = desc_matrix(a["descs"], stats)
        names = list(others)
        # reference distribution: each other-real crop vs the rest of the others (own clip left out)
        refd = []
        for n in names:
            Rn, _ = desc_matrix(others[n]["descs"], stats)
            Ro = np.concatenate([desc_matrix(others[m]["descs"], stats)[0] for m in names if m != n] or [np.zeros((0, R.shape[1]))])
            if len(Ro):
                refd.extend(knn_dist(Rn, Ro))
        if not refd:  # only one real clip: leave-one-out inside it
            refd = [np.sort(np.linalg.norm(R - R[i], axis=1))[1:4].mean() for i in range(len(R))]
        dq = knn_dist(Q, R)
        per = [score_vs_ref(x, refd, "high", 1e-3) for x in dq]
        sc["looks_real"] = nanmean(per)
        raw["knn_dist"] = float(np.nanmedian(dq)); raw["knn_real"] = float(np.median(refd))
        reasons["looks_real"] = "drone crops look unlike the real drones (shape/texture/colour)"
    # box size relative to the frame vs real (one-sided: only "bigger than real" costs points)
    rsz = [math.log(v) for r in others.values() for v in r.get("rel_sizes", [])]
    asz = [math.log(v) for v in a.get("rel_sizes", [])]
    if rsz and asz:
        s_size = nanmean([score_vs_ref(v, rsz, "high", 0.15) for v in asz])
        raw["size_score"] = s_size
        raw["size_pct"] = 100 * math.exp(float(np.median(asz))); raw["size_pct_real"] = 100 * math.exp(float(np.median(rsz)))
        knn = sc.get("looks_real", float("nan"))
        raw["knn_score"] = knn
        # a penalty factor, not an average: a good size must not hide bad-looking crops
        sc["looks_real"] = knn * s_size / 100.0 if np.isfinite(knn) else s_size
        if not np.isfinite(knn) or (s_size < knn and s_size < 70):
            reasons["looks_real"] = ("drones are bigger in the picture than the real ones (box size %.1f%% of the frame, real %.1f%%)"
                                     % (raw["size_pct"], raw["size_pct_real"]))

    # 2 clean_edges
    es = [e for e in a["edges"] if e]
    if es and ref["edge"]["halo"]:
        per = [nanmean([score_vs_ref(e["halo"], ref["edge"]["halo"], "both", 0.1),
                        score_vs_ref(e["sharp"], ref["edge"]["sharp"], "both", 0.05),
                        score_vs_ref(e["fringe"], ref["edge"]["fringe"], "high", 0.05)]) for e in es]
        sc["clean_edges"] = nanmean(per)
        zh = zsign(np.median([e["halo"] for e in es]), ref["edge"]["halo"], 0.1)
        zs = zsign(np.median([e["sharp"] for e in es]), ref["edge"]["sharp"], 0.05)
        zf = zsign(np.median([e["fringe"] for e in es]), ref["edge"]["fringe"], 0.05)
        raw["halo_z"], raw["sharp_z"], raw["fringe_z"] = zh, zs, zf
        worst = max([(abs(zh), "halo"), (abs(zs), "sharp"), (max(zf, 0), "fringe")])[1]
        dark = np.median([e.get("pol", -1.0) for e in es]) < 0  # drone darker than its background
        reasons["clean_edges"] = {"halo": (("drone edges show a bright halo" if dark else "drone edges show a dark halo") if zh < 0
                                           else ("drone has a thick dark outline" if dark else "drone has a thick bright glow")),
                                  "sharp": ("drone edges much harder than real ones (pasted look)" if zs > 0
                                            else "drone edges much softer than real ones"),
                                  "fringe": "a colour fringe runs around the drone"}[worst]
    else:
        sc["clean_edges"] = float("nan")

    # 3 light_match (size-matched real crops)
    rl = ref["light"]
    if a["lights"] and rl:
        rs = np.array([l["size"] for l in rl])
        per, zz = [], {"contrast": [], "bright": [], "sharp": []}
        for l in a["lights"]:
            idx = np.argsort(np.abs(np.log(rs) - math.log(l["size"])))[:max(15, min(40, len(rs)))]
            sub = [rl[j] for j in idx]
            vals = []
            for k, fl in (("contrast", .25), ("bright", .1), ("sharp", .3)):
                r_ = [s[k] for s in sub]
                vals.append(score_vs_ref(l[k], r_, "both", fl))
                zz[k].append(zsign(l[k], r_, fl))
            per.append(nanmean(vals))
        sc["light_match"] = nanmean(per)
        m = {k: float(np.median(v)) for k, v in zz.items()}
        raw.update({"contrast_z": m["contrast"], "bright_z": m["bright"], "blur_z": m["sharp"]})
        k = max(m, key=lambda x: abs(m[x]))
        reasons["light_match"] = {"contrast": "drone contrast against the background is " + ("much higher" if m[k] > 0 else "much lower") + " than real ones",
                                  "bright": "drone is much " + ("brighter" if m[k] > 0 else "darker") + " than real ones",
                                  "sharp": "drone much " + ("sharper" if m[k] > 0 else "blurrier") + " than real ones"}[k]

    # 4 difficulty: bell centred on the detector confidence measured on the (other) real clips
    d = a["det"]
    rdet = [r["det"] for r in others.values() if r.get("det")]
    if use_det and d:
        centre = float(np.median([r["mean_conf"] for r in rdet])) if rdet else 0.5
        sc["difficulty"] = float(100 * math.exp(-0.5 * ((d["mean_conf"] - centre) / DIFF_WIDTH) ** 2))
        raw.update({"recall": d["recall"], "mean_conf": d["mean_conf"], "fp_per_frame": d["fp_per_frame"],
                    "conf_real": centre})
        reasons["difficulty"] = (("easier for the detector than the real clips (mean confidence %.2f, real %.2f)"
                                  if d["mean_conf"] > centre else
                                  "harder for the detector than the real clips (mean confidence %.2f, real %.2f)")
                                 % (d["mean_conf"], centre)) + ", finds %.0f%% of the drones" % (100 * d["recall"])
    else:
        sc["difficulty"] = float("nan")

    # 7 background: black borders (absolute) and detector hits on unlabelled background (vs real)
    border = a.get("border", 0.0)
    parts_bg = {"border": 100.0 * float(np.clip(1 - (border - 0.005) / 0.05, 0, 1))}
    if use_det and d and "bg_det_per_frame" in d:
        rb = [r["bg_det_per_frame"] for r in rdet if "bg_det_per_frame" in r]
        if rb:
            parts_bg["det"] = score_vs_ref(d["bg_det_per_frame"], rb, "high", 1.0)
            raw["bg_det_per_frame"] = d["bg_det_per_frame"]
    raw["black_border"] = border
    k = min(parts_bg, key=parts_bg.get)
    sc["background"] = parts_bg[k]
    reasons["background"] = ("black border around the picture in %.0f%% of the frame edge" % (100 * border) if k == "border" else
                             "detector fires %.1f times per frame on the background (unlabelled drone-like things in it)"
                             % d["bg_det_per_frame"])

    # 5 motion_consistency
    parts = []
    a_flow_bad = False
    if a["flow"] and ref["flow"]:
        parts.append(nanmean([score_vs_ref(e, ref["flow"], "high", 0.02) for e in a["flow"]]))
        raw["flow_err"] = float(np.median(a["flow"]))
        a_flow_bad = True
    if a["drop_units"] and ref["drop"]:
        parts.append(nanmean([score_vs_ref(u, ref["drop"], "high", 1.5) for u in a["drop_units"]]))
    sc["motion_consistency"] = nanmean(parts)
    raw["dropped_boxes"] = a["drop_n"]
    flow_bad = a_flow_bad and (len(parts) == 1 or parts[0] <= parts[1])
    reasons["motion_consistency"] = (f"image content inside the box does not move with the box (flow error {raw.get('flow_err', 0):.2f} box sizes)"
                                     if flow_bad else f"box flickers: {a['drop_n']} dropped boxes inside tracks")

    # 6 plausible_flight
    if a["flight_units"] and ref["fu"]["pos"]:
        per = [nanmean([score_vs_ref(u[k], ref["fu"][k], "high", 1.5) for k in ("pos", "size", "acc")]) for u in a["flight_units"]]
        sc["plausible_flight"] = nanmean(per)
        t = a["flight_tot"]
        raw.update({"pos_jumps": t["pos"], "size_jumps": t["size"], "acc_outliers": t["acc"]})
        w_ = max([(t["pos"], "box jumps %d times" % t["pos"]), (t["size"], "box size jumps %d times" % t["size"]),
                  (t["acc"], "flight path accelerates implausibly %d times" % t["acc"])])
        reasons["plausible_flight"] = w_[1]
    else:
        sc["plausible_flight"] = float("nan")

    sc.update(dict.fromkeys(SCENE_SUBS, float("nan")))
    scene = a.get("scene", {})
    raw.update(scene)
    if "full_hidden_s" in scene:
        duration = scene["full_hidden_s"]
        unexplained = scene["unexplained_hidden_frames"]
        partial = scene.get("partial_share")
        parts = [100 * min(1, 1.5 / duration) if duration else 100,
                 100 / (1 + unexplained)]
        detail = (f"The longest full occlusion lasted {duration:.2f} s. "
                  f"{unexplained} disappearance frames had no listed occluder.")
        if partial is not None:
            parts.append(100 * min(1, partial / 0.3))
            detail = f"{partial:.0%} of recorded partial or full occlusion frames were partial. " + detail
        sc["occlusion_realism"] = float(np.mean(parts))
        reasons["occlusion_realism"] = detail
    if "projection_error" in scene:
        error = scene["projection_error"]
        sc["projection_consistency"] = 100.0 if error <= 0.1 + 1e-12 else 10 / error
        reasons["projection_consistency"] = f"Median box-width error against camera projection was {error:.1%}."
    return sc, reasons, raw


def stress_raw(a, lowc_thr):
    ct = [np.expm1(l["contrast"]) for l in a["lights"]]
    share = float(np.mean([c < lowc_thr for c in ct])) if ct else 0.0
    return stress_stats(a["tracks"], a["cam"], a["n_frames"], a["fps"], a["shape"], share)


def stress_score(st, targets):
    keys = ("crossings", "shake", "lowc", "exits")
    return float(np.mean([100 * min(1.0, st[k] / targets[k]) for k in keys]))


def weighted(sc, weights):
    num = den = 0.0
    for k, w in weights.items():
        v = sc.get(k, float("nan"))
        if v is not None and np.isfinite(v):
            num += w * v; den += w
    return num / den if den else float("nan")


def reason_for(sc, reasons):
    cand = [(sc[k], k) for k in TRAIN_W if k in reasons and np.isfinite(sc.get(k, float("nan")))]
    if not cand:
        return "not enough data"
    v, k = min(cand)
    return reasons[k] if v < 70 else "no weak spot found"


# ------------------------------------------------------------------ driver
def find_synth_clips(run):
    base = Path(run) / "clips"
    out = []
    if base.is_dir():
        for d in sorted(base.iterdir()):
            if (d / "clip.mp4").is_file() and (d / "gt.txt").is_file():
                out.append((f"{Path(run).parent.name}/{Path(run).name}/{d.name}", d / "clip.mp4", d / "gt.txt"))
    return out


def find_real_clips(root):
    root = Path(root)
    if not root.is_dir():
        return []
    cands = [root] if (root / "video.mp4").is_file() else sorted(p for p in root.iterdir() if p.is_dir())
    return [(c.name, c / "video.mp4", c / "gt" / "gt.txt") for c in cands
            if (c / "video.mp4").is_file() and (c / "gt" / "gt.txt").is_file()]


def strip_jpg(a, n=6):
    cs = a["crops"]
    if not cs:
        return ""
    idx = np.linspace(0, len(cs) - 1, min(n, len(cs))).astype(int)
    tiles = []
    for j in idx:
        c = cs[j]["crop"].copy()
        bx, by, bw, bh = cs[j]["box"]
        cv2.rectangle(c, (bx, by), (bx + bw, by + bh), (0, 255, 0), 1)
        s = 150.0 / c.shape[0]
        tiles.append(cv2.resize(c, (max(int(c.shape[1] * s), 8), 150), interpolation=cv2.INTER_LINEAR))
    ok, buf = cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode() if ok else ""


def csv_value(v):
    """Rounded number; an empty cell (not the text "nan") when a score could not be measured."""
    if isinstance(v, (float, np.floating)):
        return round(float(v), 3) if np.isfinite(v) else ""
    return v


def fmt(v):
    return "-" if v is None or not np.isfinite(v) else f"{v:.0f}"


def write_report(rows, path):
    rows = sorted(rows, key=lambda r: (r["is_real"], r["training_value"] if np.isfinite(r["training_value"]) else 1e9))
    h = ["<html><head><meta charset='utf-8'><title>Clip grades</title><style>body{font-family:sans-serif;margin:20px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:8px}.s span{display:inline-block;margin-right:12px}"
         ".bad{color:#b00;font-weight:bold}img{max-width:100%}</style></head><body><h1>Clip grades</h1>"
         "<p>0-100, 100 = like the real practice clips. Worst clips first. Real clips at the bottom (calibration). "
         "DINOv2 needs a download: not used (descriptor distance instead).</p>"]
    for r in rows:
        sub = " ".join(f"<span class='{'bad' if np.isfinite(r[k]) and r[k] < 50 else ''}'>{k} {fmt(r[k])}</span>" for k in SUBS)
        scene_reasons = "".join(f"<div>{html.escape(r[k + '_reason'])}</div>" for k in SCENE_SUBS
                                if r.get(k + "_reason") and r[k + "_reason"] != r["reason"])
        h.append(f"<div class='c'><b>{html.escape(r['clip'])}</b>{' (REAL)' if r['is_real'] else ''} - training_value {fmt(r['training_value'])}, "
                 f"tracker_stress_value {fmt(r['tracker_stress_value'])}<div class='s'>{sub}</div>"
                 f"<div>Why: {html.escape(r['reason'])}</div>{scene_reasons}<img src='data:image/jpeg;base64,{r['_strip']}'></div>")
    h.append("</body></html>")
    Path(path).write_text("\n".join(h), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grade synthetic clips against the real practice clips.")
    ap.add_argument("runs", nargs="+", help="synthetic run folders (each has clips/<name>/clip.mp4)")
    ap.add_argument("--real", nargs="+", required=True, help="real clip folder(s) or a folder of them")
    ap.add_argument("--weights", default=None, help="detector weights (.pt); omit to skip the difficulty score")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="0")
    args = ap.parse_args(argv)
    t0 = time.time()
    weights = args.weights
    if weights:
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            print("ultralytics not installed: difficulty score skipped")
            weights = None
    device = pick_device(args.device) if weights else args.device
    if weights and device != args.device:
        print("no CUDA: detector runs on the CPU (slow)")
    real_clips = [c for r in args.real for c in find_real_clips(r)]
    if not real_clips:
        sys.exit("No real clips found (need folders with video.mp4 and gt/gt.txt).")
    synth = [c for r in args.runs for c in find_synth_clips(r)]
    if not synth:
        sys.exit("No synthetic clips found (need RUN/clips/<name>/clip.mp4 + gt.txt).")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    real = {}
    for n, v, g in real_clips:
        print("analysing real", n, flush=True)
        try:
            real[n] = analyze_clip(v, g, weights, device)
        except (ValueError, OSError, cv2.error) as e:  # one broken real clip must not stop the run
            print("  skipped:", e)
    if not real:
        sys.exit("No usable real clips (video.mp4 unreadable or gt/gt.txt empty).")
    lowc_thr = float(np.percentile(build_reference(real)["contrast"], 25)) if real else 0.0
    rstress = {n: stress_raw(a, lowc_thr) for n, a in real.items()}
    targets = {k: max(max(s[k] for s in rstress.values()), STRESS_FLOORS[k]) for k in STRESS_FLOORS}
    rows = []

    def make_row(name, a, is_real):
        sc, why, raw = grade_clip(a, real, bool(weights), exclude=name if is_real else None)
        st = rstress[name] if is_real else stress_raw(a, lowc_thr)
        sc["tracker_stress"] = stress_score(st, targets)
        r = {"clip": name, "is_real": is_real}
        r.update({k: sc.get(k, float("nan")) for k in SUBS})
        r["training_value"] = weighted(sc, TRAIN_W)
        r["tracker_stress_value"] = weighted(sc, STRESS_W)
        r["reason"] = reason_for(sc, why)
        r.update({f"{k}_reason": why.get(k, "") for k in SCENE_SUBS})
        r.update({f"raw_{k}": v for k, v in {**raw, **{f"stress_{k}": v for k, v in st.items()}}.items()})
        r["_strip"] = strip_jpg(a)
        return r

    for n, a in real.items():
        rows.append(make_row(n, a, True))
    for n, v, g in synth:
        print("grading", n, flush=True)
        try:
            a = analyze_clip(v, g, weights, device)
        except Exception as e:  # keep going on a broken clip
            print("  skipped:", e)
            continue
        rows.append(make_row(n, a, False))
    cols = (["clip", "is_real"] + SUBS + ["training_value", "tracker_stress_value", "reason"]
            + [f"{k}_reason" for k in SCENE_SUBS])
    extra = sorted({k for r in rows for k in r if k.startswith("raw_")})
    with open(out / "grades.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + extra, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_value(v) for k, v in r.items() if k != "_strip"})
    write_report(rows, out / "report.html")
    print("\nReal clips (calibration, should be high on looks_real/clean_edges/light_match/motion/flight/background):")
    for r in rows:
        if r["is_real"]:
            print("  " + r["clip"][:40].ljust(40), " ".join(f"{k[:6]}={fmt(r[k])}" for k in SUBS + ["training_value"]))
    syn = sorted((r for r in rows if not r["is_real"]),
                 key=lambda r: r["training_value"] if np.isfinite(r["training_value"]) else 1e9)
    print("\nSynthetic clips, worst first (training_value):")
    for i, r in enumerate(syn, 1):
        print(f"  {i:3d}. {r['clip'][:56].ljust(56)} train={fmt(r['training_value'])} stress={fmt(r['tracker_stress_value'])} - {r['reason']}")
    print(f"\nWrote {out / 'grades.csv'} and {out / 'report.html'}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
