"""Build generator assets from labelled real footage (run once).

    python -m synth.prepare_assets --clips CLIP_DIR [CLIP_DIR ...] --images IMG_DIR --cache CACHE_JSON --out ASSET_DIR

Writes to ASSET_DIR (keep it outside git):
  crops/*.png      BGRA drone cut-outs (soft alpha from the difference to an inpainted sky estimate)
  crops.json       per crop: source, size, tone (dark/light), bg_ref (BGR mean of the sky around it), sharpness
  bg_video/<name>.mp4 + <name>.json   real background clips with every labelled drone replaced by a temporal plate from nearby frames (inpaint fallback),
                   plus the per-frame camera motion (cumulative 2x3 affine) so pasted drones move with the scene
  bg_still/*.jpg   still backgrounds (labelled images with drones painted out), used as a minority "other scene"

Clip dirs use the fara practice layout: video.mp4 + gt/gt.txt. Never pass the held-out evaluation clip here.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


def load_gt(path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    out: dict[int, list] = {}
    if not path.exists() or path.stat().st_size == 0:
        return out
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    for r in a:
        out.setdefault(int(r[0]), []).append((int(r[1]), *map(float, r[2:6])))
    return out


def paint_out(frame: np.ndarray, boxes, grow: float = 0.35) -> np.ndarray:
    """Remove drones: inpaint each (grown) box locally. Fast because only small ROIs are touched."""
    H, W = frame.shape[:2]
    out = frame.copy()
    for (_, x, y, w, h) in boxes:
        gx, gy = w * grow + 4, h * grow + 4
        x0, y0 = int(max(x - gx, 0)), int(max(y - gy, 0))
        x1, y1 = int(min(x + w + gx, W)), int(min(y + h + gy, H))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        m = int(max(w, h) * 0.6) + 8  # context ring for the inpainting
        X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, W), min(y1 + m, H)
        roi = out[Y0:Y1, X0:X1]
        mask = np.zeros(roi.shape[:2], np.uint8)
        mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 255
        out[Y0:Y1, X0:X1] = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)
    return out


def cut_out(img: np.ndarray, x: float, y: float, w: float, h: float, margin: float = 0.4):
    """Return (bgra crop, meta) or None. Alpha = smooth step of |pixel - inpainted sky| / noise."""
    H, W = img.shape[:2]
    mx, my = w * margin + 3, h * margin + 3
    x0, y0 = int(max(x - mx, 0)), int(max(y - my, 0))
    x1, y1 = int(min(x + w + mx, W)), int(min(y + h + my, H))
    if x1 - x0 < 8 or y1 - y0 < 6 or w < 6 or h < 4:
        return None
    crop = img[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    bx0, by0 = int(x - x0), int(y - y0)
    bx1, by1 = int(np.ceil(x + w - x0)), int(np.ceil(y + h - y0))
    mask[max(by0 - 1, 0):by1 + 1, max(bx0 - 1, 0):bx1 + 1] = 255
    if mask.all():
        return None
    sky = cv2.inpaint(crop, mask, 5, cv2.INPAINT_TELEA)
    diff = np.abs(crop.astype(np.float32) - sky.astype(np.float32)).max(axis=2)
    ring = diff[mask == 0]
    noise = float(np.percentile(ring, 95)) if ring.size else 4.0
    t0, t1 = noise + 2.0, noise + 2.0 + max(12.0, 2.5 * noise)
    alpha = np.clip((diff - t0) / (t1 - t0), 0, 1)
    alpha[mask == 0] = 0
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    if alpha.sum() < 6:
        return None
    ys, xs = np.nonzero(alpha > 0.25)
    if len(xs) < 4:
        return None
    # tight crop around the drone body
    tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = 2
    tx0, ty0 = max(tx0 - pad, 0), max(ty0 - pad, 0)
    tx1, ty1 = min(tx1 + pad, crop.shape[1]), min(ty1 + pad, crop.shape[0])
    rgb = crop[ty0:ty1, tx0:tx1]
    a = alpha[ty0:ty1, tx0:tx1]
    ring_px = sky[mask == 0] if (mask == 0).any() else sky.reshape(-1, 3)
    bg_ref = ring_px.reshape(-1, 3).mean(0)
    luma_d = float((cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32) * a).sum() / max(a.sum(), 1e-6))
    luma_b = float(0.114 * bg_ref[0] + 0.587 * bg_ref[1] + 0.299 * bg_ref[2])
    sharp = float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    bgra = np.dstack([rgb, (a * 255).astype(np.uint8)])
    meta = dict(w=int(rgb.shape[1]), h=int(rgb.shape[0]), tone="dark" if luma_d < luma_b else "light",
                contrast=round(abs(luma_d - luma_b) / max(luma_b, 1.0), 3), bg_ref=[round(float(v), 1) for v in bg_ref],
                sharpness=round(sharp, 1), fill=round(float(a.mean()), 3), bg_noise=round(noise, 1))
    return bgra, meta


def camera_motion(frames_gray: list[np.ndarray]) -> list[list[list[float]]]:
    """Cumulative similarity transform per frame (frame k coords -> frame 0 coords is inv; we store 0 -> k)."""
    acc = np.eye(3)
    out = [acc[:2].tolist()]
    prev = frames_gray[0]
    for g in frames_gray[1:]:
        M = None
        p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 12)
        if p0 is not None and len(p0) >= 8:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None)
            ok = st.ravel() == 1
            if ok.sum() >= 8:
                M, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        step = np.eye(3)
        if M is not None:
            step[:2] = M
        acc = step @ acc
        out.append(acc[:2].tolist())
        prev = g
    return out


PLATE_OFFSETS = (6, 10, 15, 22, 30, 40)  # try small |d| first, +d then -d
PLATE_WIN = max(PLATE_OFFSETS)
_MASK_PAD, _RING, _FEATH = 6, 6, 9


def _plate_fill_box(out, frames, k, box, gt, T, Tinv, n, grow=0.35) -> bool:
    """Fill one grown GT box of out (frame k) from a nearby frame warped into frame-k coordinates."""
    H, W = out.shape[:2]
    _, x, y, w, h = box
    gx, gy = w * grow + 4, h * grow + 4
    x0, y0 = int(max(x - gx, 0)), int(max(y - gy, 0))
    x1, y1 = int(min(x + w + gx, W)), int(min(y + h + gy, H))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return True
    pad = _MASK_PAD + _RING + _FEATH
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
    chk = (x0 - 14, y0 - 14, x1 + 14, y1 + 14)
    roi_c = np.array([[X0, Y0, 1], [X1, Y0, 1], [X1, Y1, 1], [X0, Y1, 1]], np.float64).T
    for mag in PLATE_OFFSETS:
        for d in (mag, -mag):
            j = k + d
            if j < 0 or j >= n or j not in frames:
                continue
            M = T[j] @ Tinv[k]  # frame-k coords -> frame-j coords
            c = (M @ roi_c)[:2]
            if c[0].min() < 0 or c[1].min() < 0 or c[0].max() > W or c[1].max() > H:
                continue
            Minv = T[k] @ Tinv[j]
            hit = False
            for (_, bx, by, bw, bh) in gt.get(j + 1, []):
                q = Minv @ np.array([[bx, bx + bw, bx + bw, bx], [by, by, by + bh, by + bh], [1, 1, 1, 1]], np.float64)
                if q[0].min() < chk[2] and q[0].max() > chk[0] and q[1].min() < chk[3] and q[1].max() > chk[1]:
                    hit = True
                    break
            if hit:
                continue
            Mr = M.copy()
            Mr[:, 2] = M[:, 0] * X0 + M[:, 1] * Y0 + M[:, 2]
            patch = cv2.warpAffine(frames[j], Mr[:2], (X1 - X0, Y1 - Y0),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            rh, rw = Y1 - Y0, X1 - X0
            ring = np.zeros((rh, rw), np.uint8)
            ring[max(y0 - _RING - Y0, 0):y1 + _RING - Y0, max(x0 - _RING - X0, 0):x1 + _RING - X0] = 1
            ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 0
            cur = out[Y0:Y1, X0:X1]
            patch = patch.astype(np.float32)
            if ring.any():
                sel = ring.astype(bool)
                patch += (cur[sel].astype(np.float32).mean(0) - patch[sel].mean(0))
            m = np.zeros((rh, rw), np.float32)
            m[max(y0 - _MASK_PAD - Y0, 0):y1 + _MASK_PAD - Y0, max(x0 - _MASK_PAD - X0, 0):x1 + _MASK_PAD - X0] = 1
            m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
            out[Y0:Y1, X0:X1] = np.clip(cur * (1 - m) + patch * m, 0, 255).astype(np.uint8)
            return True
    return False


def prep_clip(clip: Path, out: Path, crops: list, crop_every: int, max_bg_frames: int) -> None:
    t_start = time.time()
    gt = load_gt(clip / "gt" / "gt.txt")
    cap = cv2.VideoCapture(str(clip / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    name = clip.name.split("_")[-1] if clip.name.split("_")[-1] in ("easy", "medium", "hard") else clip.name
    # pass 1: camera motion on the RAW frames (RANSAC ignores the small drones)
    grays = []
    while len(grays) < max_bg_frames:
        ok, frame = cap.read()
        if not ok:
            break
        grays.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (480, 270)))
    cap.release()
    n = len(grays)
    if n == 0:
        print(f"[bg] {name}: no frames")
        return
    mot = camera_motion(grays)
    del grays
    for m in mot:  # motion was estimated at 1/4 scale: rescale translation
        m[0][2] *= 4.0
        m[1][2] *= 4.0
    T = []
    for m in mot:
        t = np.eye(3)
        t[:2] = m
        T.append(t)
    Tinv = [np.linalg.inv(t) for t in T]
    t_pass1 = time.time() - t_start
    # pass 2: temporal background plate fill with a sliding buffer of raw frames
    cap = cv2.VideoCapture(str(clip / "video.mp4"))
    frames: dict[int, np.ndarray] = {}
    nxt = 0
    vw = None
    n_plate = n_inpaint = 0
    t2 = time.time()
    for k in range(n):
        while nxt < n and nxt <= k + PLATE_WIN:
            ok, fr = cap.read()
            if not ok:
                n = nxt
                break
            frames[nxt] = fr
            nxt += 1
        for old in [i for i in frames if i < k - PLATE_WIN]:
            del frames[old]
        if k not in frames:
            break
        raw = frames[k]
        f = k + 1
        boxes = gt.get(f, [])
        if f % crop_every == 0:
            for (tid, x, y, w, h) in boxes:
                r = cut_out(raw, x, y, w, h)
                if r:
                    bgra, meta = r
                    fn = f"clip_{name}_{f:05d}_{tid}.png"
                    cv2.imwrite(str(out / "crops" / fn), bgra)
                    crops.append(dict(file=fn, source=f"practice:{name}", **meta))
        clean = raw.copy()
        for b in boxes:
            if _plate_fill_box(clean, frames, k, b, gt, T, Tinv, n):
                n_plate += 1
            else:
                clean = paint_out(clean, [b])
                n_inpaint += 1
        if vw is None:
            vw = cv2.VideoWriter(str(out / "bg_video" / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (clean.shape[1], clean.shape[0]))
        vw.write(clean)
    cap.release()
    if vw:
        vw.release()
    n = min(n, k + 1)
    json.dump(dict(name=name, fps=fps, n_frames=n, motion=mot[:n]), open(out / "bg_video" / f"{name}.json", "w"))
    tot = max(n_plate + n_inpaint, 1)
    print(f"[bg] {name}: {n} frames; boxes: plate {n_plate} ({100 * n_plate / tot:.0f}%), inpaint fallback {n_inpaint}; "
          f"pass1 {t_pass1:.1f}s, pass2 {time.time() - t2:.1f}s ({(time.time() - t_start) / n:.3f} s/frame total)")


def prep_images(img_dir: Path, cache: Path, out: Path, crops: list, max_still: int) -> None:
    info = json.load(open(cache))["information"]
    labels = {os.path.basename(k): v for k, v in info.items()}
    n_still = 0
    for fn in sorted(os.listdir(img_dir)):
        if fn not in labels:
            continue
        img = cv2.imread(str(img_dir / fn))
        if img is None:
            continue
        H, W = img.shape[:2]
        boxes = []
        for l in labels[fn]["labels"]:
            cx, cy, w, h = l[1] * W, l[2] * H, l[3] * W, l[4] * H
            boxes.append((0, cx - w / 2, cy - h / 2, w, h))
        for i, (_, x, y, w, h) in enumerate(boxes):
            if w < 10:
                continue
            r = cut_out(img, x, y, w, h)
            if r:
                bgra, meta = r
                cfn = f"fara_{Path(fn).stem}_{i}.png"
                cv2.imwrite(str(out / "crops" / cfn), bgra)
                crops.append(dict(file=cfn, source="fara_train", **meta))
        if n_still < max_still and len(boxes) <= 2:
            cv2.imwrite(str(out / "bg_still" / f"fara_{Path(fn).stem}.jpg"), paint_out(img, boxes, 0.5))
            n_still += 1
    print(f"[img] crops so far {len(crops)}, stills {n_still}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="*", default=[])
    p.add_argument("--images", default=None)
    p.add_argument("--cache", default=None, help=".images_cache.json with the labels of --images")
    p.add_argument("--out", required=True)
    p.add_argument("--crop-every", type=int, default=3)
    p.add_argument("--max-bg-frames", type=int, default=100000)
    p.add_argument("--max-still", type=int, default=300)
    p.add_argument("--only-video", action="store_true",
                   help="redo only the bg_video clips: skip stills/images, keep existing non-practice crops")
    a = p.parse_args()
    out = Path(a.out)
    for d in ("crops", "bg_video", "bg_still"):
        (out / d).mkdir(parents=True, exist_ok=True)
    crops: list = []
    cj = out / "crops.json"
    if a.only_video and cj.exists():
        crops = [c for c in json.load(open(cj)) if not str(c.get("source", "")).startswith("practice:")]
    for c in a.clips:
        prep_clip(Path(c), out, crops, a.crop_every, a.max_bg_frames)
    if a.images and a.cache and not a.only_video:
        prep_images(Path(a.images), Path(a.cache), out, crops, a.max_still)
    json.dump(crops, open(out / "crops.json", "w"), indent=0)
    tones = {t: sum(c["tone"] == t for c in crops) for t in ("dark", "light")}
    print(f"crops: {len(crops)} {tones}")


if __name__ == "__main__":
    main()
