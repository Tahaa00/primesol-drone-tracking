"""Relative depth for the background photos (used for parallax layers and occlusion behind trees/buildings).

    python -m synth.depth --photos ASSETS/bg_photo [--force]

depth_for_photo(path) -> float32 HxW (long side <= 960), "relative depth" r in [0, 1], larger = farther, sky = exactly 1.0.
r is log-metric: metres = 5 * 80 ** r  (bottom row of the frame ~ 5 m, horizon ~ 400 m, sky = inf), see rel_to_metres().
The map has the photo's own aspect ratio, so PhotoBG can crop/resize it exactly like the image.

Backends, first hit wins:
  1. precomputed Depth Anything V2 Small maps  <assets>/bg_photo_depth/<stem>_depth.png  (16 bit disparity, 65535 = nearest;
     never overwritten here). Disparity -> metres: 1/Z = 1/400 + (1/5 - 1/400) * disp**0.5 (the sqrt is a perceptual
     compression so mid-distance trees get a realistic 10-40 m instead of ~80 m); sky = near-zero disparity above the horizon.
  2. cache <photo_stem>_depth.png next to the photo (+ <photo_stem>_depth.json with the backend name)
  3. Depth Anything V2 Small through `transformers`, model dir <assets>/../models/depth-anything-v2-small-hf or env
     SYNTH_DEPTH_MODEL (skipped when transformers or the model is missing)
  4. fallback (no model): sky mask from colour/texture + the hand-made horizon in photo_horizons.yaml, ground depth from the
     image row, trees/buildings poking above the horizon get a depth from their height above it, edge-aware (guided filter)
     smoothing against the image so silhouettes keep their own depth.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

WORK = 960                       # long side of the returned map
Z_NEAR, Z_FAR = 5.0, 400.0
R_SPAN = math.log(Z_FAR / Z_NEAR)
F_OUT, H_OUT = 1663.0, 1080.0    # pinhole of the 1080p output (matches generate.py)
HORIZON_FILE = Path(__file__).parent / "photo_horizons.yaml"
HEIGHT_M = {"city": 12.0, "mountains": 120.0, "mountain": 120.0}   # assumed (height above eye) of skyline objects, default 5 m
SKY_R = 1.0


def rel_to_metres(r):
    """Relative depth (0..1, 1 = sky) -> metres (sky = inf)."""
    r = np.asarray(r, np.float32)
    return np.where(r >= 0.9999, np.inf, Z_NEAR * np.exp(np.minimum(r, 0.9999) * R_SPAN)).astype(np.float32)


def metres_to_rel(z):
    z = np.asarray(z, np.float32)
    r = np.log(np.clip(z, Z_NEAR, Z_FAR) / Z_NEAR) / R_SPAN
    return np.where(np.isfinite(z), np.minimum(r, 0.995), SKY_R).astype(np.float32)


def _horizons() -> dict:
    try:
        return {str(k): float(v) for k, v in (yaml.safe_load(open(HORIZON_FILE)) or {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        raise OSError(f"cannot read {path}")
    s = WORK / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def _horizon_row(stem: str, h: int, w: int) -> float | None:
    """Hand horizon (fraction of the 16:9 centre cover-crop height) -> row in the photo."""
    hz = _horizons().get(stem)
    if hz is None:
        return None
    ch = min(h, w * 9 / 16)
    return (h - ch) / 2 + hz * ch


def _crop_h(h: int, w: int) -> float:
    return min(h, w * 9 / 16)


def _guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k)           # noqa: E731
    mI, mp = mean(I), mean(p)
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def _top_connected(m: np.ndarray, rows: int) -> np.ndarray:
    """Keep the components of binary mask m that touch the top `rows` rows."""
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
    top = set(np.unique(lab[:max(rows, 1)][m[:max(rows, 1)] > 0]).tolist()) - {0}
    return np.isin(lab, list(top)) if top else np.zeros_like(m, bool)


def _skyline_depth(sky: np.ndarray, hor_row: float, category: str, ch: float) -> np.ndarray:
    """Per column metres of the skyline object (height above the horizon row -> distance); inf where there is none."""
    h, w = sky.shape
    top = np.where((~sky).any(0), (~sky).argmax(0), h).astype(np.float32)   # first non-sky row from the top
    height = np.maximum(hor_row - top, 0.0) / ch * H_OUT                       # px in the 1080p output
    hm = HEIGHT_M.get(category, 5.0)
    z = np.where(height > 3, F_OUT * hm / np.maximum(height, 1.0), np.inf)
    z = np.clip(z, 8.0, Z_FAR * 0.95)
    z = np.where(height > 3, z, np.inf).astype(np.float32)
    # smooth along x without touching the inf columns
    zi = np.where(np.isfinite(z), z, 1e4)
    zi = cv2.medianBlur(zi.reshape(1, -1).astype(np.float32), 5).ravel() if w > 5 else zi
    return np.where(zi < 1e4, zi, np.inf).astype(np.float32)


def _sky_from_colour(img: np.ndarray, hor_row: float | None):
    """Open sky: close to the row's median colour above the horizon, low texture, connected to the top."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    tex = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2.0)
    lim = int(hor_row) if hor_row is not None else int(h * 0.7)
    lim = int(np.clip(lim, 4, h))
    ref = np.median(lab[:lim], axis=1)                              # per-row median colour
    ref = cv2.GaussianBlur(ref.reshape(-1, 1, 3), (0, 0), 3.0).reshape(-1, 3) if lim > 8 else ref
    dist = np.linalg.norm(lab[:lim] - ref[:, None, :], axis=2)
    cand = np.zeros((h, w), bool)
    cand[:lim] = (dist < 14.0) & (tex[:lim] < 9.0)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    sky = _top_connected(cand, max(3, h // 100))
    if hor_row is None:                                             # estimate it: last mostly-sky row
        rows = np.where(sky.mean(1) > 0.5)[0]
        hor_row = float(rows.max() + 1) if len(rows) else 0.0
    return sky, hor_row


def _category(stem: str) -> str:
    return stem.rsplit("_", 1)[0].lower()


def _depth_fallback(path: Path) -> np.ndarray:
    img = _read(path)
    h, w = img.shape[:2]
    ch = _crop_h(h, w)
    hor = _horizon_row(path.stem, h, w)
    sky, hor_row = _sky_from_colour(img, hor)
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    # ground plane: Z = k / (y - yh), bottom row 5 m
    yy = np.arange(h, dtype=np.float32)[:, None]
    yh = min(hor_row, h * 0.92)
    k = Z_NEAR * (h - yh)
    zg = np.clip(k / np.maximum(yy - yh, 1e-3), Z_NEAR, Z_FAR)
    zg = np.repeat(zg, w, 1)
    zo = _skyline_depth(sky, hor_row, _category(path.stem), ch)
    z = np.minimum(zg, zo[None, :])                                 # tree/building: its own depth down to where the ground is nearer
    r = metres_to_rel(z)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    rf = _guided(g, r, 5, 1e-3)
    rf = np.clip(rf, 0, 0.995)
    rf[sky] = SKY_R
    return rf.astype(np.float32)


def _depth_from_disparity(disp: np.ndarray, stem: str, img: np.ndarray | None) -> np.ndarray:
    """Relative disparity (any scale, larger = nearer) -> relative depth r with sky = 1."""
    h, w = disp.shape
    d = disp.astype(np.float32)
    lo, hi = float(np.percentile(d, 0.5)), float(np.percentile(d, 99.5))
    dn = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    hor = _horizon_row(stem, h, w)
    top_level = float(np.median(dn[:max(3, h // 30)]))
    cand = dn < top_level + 0.035
    if hor is not None:
        cand[int(hor + 0.02 * h):] = False
    sky = _top_connected(cand, max(3, h // 100))
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    inv = 1.0 / Z_FAR + (1.0 / Z_NEAR - 1.0 / Z_FAR) * np.sqrt(dn)
    z = np.minimum(1.0 / inv, Z_FAR)
    r = metres_to_rel(z)
    r[sky] = SKY_R
    return r.astype(np.float32)


def _depth_precomputed(path: Path) -> np.ndarray | None:
    p = path.parent.parent / "bg_photo_depth" / f"{path.stem}_depth.png"
    if not p.exists():
        return None
    d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    if d.ndim == 3:
        d = d[..., 0]
    s = WORK / max(d.shape)
    d = d.astype(np.float32)
    if s < 1:
        d = cv2.resize(d, (int(d.shape[1] * s), int(d.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return _depth_from_disparity(d, path.stem, None)


def _model_dir(path: Path) -> Path:
    env = os.environ.get("SYNTH_DEPTH_MODEL")
    return Path(env) if env else path.parent.parent.parent / "models" / "depth-anything-v2-small-hf"


def _depth_model(path: Path) -> np.ndarray | None:
    """Depth Anything V2 Small via transformers (output = disparity). None when transformers/model are missing."""
    md = _model_dir(path)
    if not md.is_dir():
        return None
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        return None
    proc = AutoImageProcessor.from_pretrained(str(md))
    model = AutoModelForDepthEstimation.from_pretrained(str(md)).eval()
    img = _read(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        out = model(**proc(images=rgb, return_tensors="pt"))
    disp = out.predicted_depth[0].float().cpu().numpy()
    disp = cv2.resize(disp, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    return _depth_from_disparity(disp, path.stem, img)


def _have_model(path: Path) -> bool:
    import importlib.util
    return _model_dir(path).is_dir() and importlib.util.find_spec("transformers") is not None


def occluder_score(r: np.ndarray, hor_frac: float = 0.0, zmax: float = 45.0) -> float:
    """Share of the frame (rows 10-85 %) that lies >= ~2 % of the width inside an object nearer than zmax metres:
    where a drone farther than that can hide completely. hor_frac is unused (kept for the CLI)."""
    h, w = r.shape
    m = (rel_to_metres(r[int(h * 0.1):int(h * 0.85)]) < zmax).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return float(np.mean(dt >= 0.02 * w))


def depth_for_photo(path, force: bool = False, return_backend: bool = False):
    path = Path(path)
    pre = None if force else _depth_precomputed(path)
    cache, meta = path.with_name(f"{path.stem}_depth.png"), path.with_name(f"{path.stem}_depth.json")
    if pre is None and not force and cache.exists() and meta.exists():
        try:
            m = json.load(open(meta))
            fresh = m.get("mtime") == path.stat().st_mtime
            if fresh and (m.get("backend") != "fallback" or not _have_model(path)):
                r = cv2.imread(str(cache), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
                return (r, m["backend"]) if return_backend else r
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    backend, r = "precomputed", pre
    if r is None:
        backend, r = "model", _depth_model(path)
    if r is None:
        backend, r = "fallback", _depth_fallback(path)
    if backend != "precomputed":
        try:
            cv2.imwrite(str(cache), np.round(np.clip(r, 0, 1) * 65535).astype(np.uint16))
            json.dump(dict(backend=backend, mtime=path.stat().st_mtime),
                      open(meta, "w"))
        except OSError:
            pass
    return (r, backend) if return_backend else r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, help="folder with the background photos (ASSETS/bg_photo)")
    ap.add_argument("--force", action="store_true", help="recompute (skips precomputed maps)")
    a = ap.parse_args()
    files = sorted(Path(a.photos).glob("*.jpg"))
    if not files:
        sys.exit(f"no .jpg photos in {a.photos}")
    counts: dict = {}
    for f in files:
        r, b = depth_for_photo(f, a.force, True)
        counts[b] = counts.get(b, 0) + 1
        print(f"{f.name:22s} backend={b:11s} sky={float((r >= 0.9999).mean()):.2f} occluders={occluder_score(r, _horizons().get(f.stem, 0.4)):.3f}", flush=True)
    print("backends used:", counts)


if __name__ == "__main__":
    main()
