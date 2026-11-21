"""Sharp sky / foreground matte of a background photo (classical, no model, no download).

    foreground_matte(photo_bgr, horizon_frac) -> float32 HxW alpha, 1 = obstacle (tree, building, ground), 0 = open sky

Why: a monocular depth map is blobby. A tree crown is one blob that swallows the sky between its branches, so a drone
"behind" the blob vanished completely, even in the open sky next to a twig. The matte follows the photo's own outline
at pixel level; thin twigs come out as partial alpha. Compositing a drone at distance Z behind the scene:

    visible_drone_alpha = drone_alpha * (1 - matte * nearer)      nearer = 1 where the scene depth < Z (coarse is fine)

so the depth only decides WHICH non-sky pixels are in front of the drone, never where their outline runs.

How: (1) sky seed = smooth region connected to the top edge, above the horizon line; (2) local sky colour model =
mean, vertical gradient and spread of the seed pixels nearby (two scales, so it follows the sky gradient and clouds); the seed is grown
into sky-coloured gaps seen through crowns; (3) soft key = distance of each pixel to that model, ramp of ~12 grey
levels; (4) obstacles stand on the ground: everything that floats (clouds, wires) is dropped; (5) guided filter with the photo as
guide snaps the alpha to the image edges.

    python -m synth.matte PHOTO.jpg [--horizon 0.35] [--out overlay.jpg]      writes a red overlay to look at
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

WORK = 480          # long side of the low-res pass (sky model); the key itself is computed at full resolution
RAMP = 12.0         # grey levels from "sky" to "object" (mixed edge pixels stay partly transparent)


def _guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.), box-filter implementation: p smoothed, edges taken from the guide I (both float32)."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.blur(I, k), cv2.blur(p, k)
    a = (cv2.blur(I * p, k) - mI * mp) / (cv2.blur(I * I, k) - mI * mI + eps)
    return cv2.blur(a, k) * I + cv2.blur(mp - a * mI, k)


def ground_row(h: int, horizon_frac: float | None) -> int:
    """First row that is surely ground/object: a margin of 15 % of the height below the horizon line (the sky often
    reaches lower between the skyline objects than the hand-set line)."""
    return int(np.clip(((0.7 if horizon_frac is None else horizon_frac) + 0.15) * h, 4, h - 1))


def sky_seed(small_bgr: np.ndarray, horizon_frac: float | None = None) -> np.ndarray:
    """Sure-sky pixels of a low-res photo (bool): smooth, connected to the top edge, above the ground row."""
    h, w = small_bgr.shape[:2]
    if horizon_frac is not None and horizon_frac <= 0:      # horizon at the top edge: the photo shows no sky at all
        return np.zeros((h, w), bool)
    g0 = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def texture(g):      # high-pass energy, not the gradient: a steep but smooth sky gradient is still sky
        return cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 4.0)), (0, 0), 1.5)
    # thin lines (wire, contrail, single twig; <= 2 low-res px) must not cut the sky off: take them out first ...
    k5 = np.ones((5, 5), np.uint8)
    flat = cv2.morphologyEx(cv2.morphologyEx(g0, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k5)
    # ... but only single lines: where most of the neighbourhood is textured (foliage, facades) nothing is sky
    busy = cv2.blur((texture(g0) >= 2.0).astype(np.float32), (31, 31)) > 0.6
    smooth = ((texture(flat) < 2.0) & ~busy).astype(np.uint8)
    smooth[ground_row(h, horizon_frac):] = 0
    n, lab = cv2.connectedComponents(smooth, connectivity=4)
    rows = max(2, h // 50)
    top = np.setdiff1d(np.unique(lab[:rows]), [0])
    seed = np.isin(lab, top) if len(top) else np.zeros((h, w), bool)
    safe = cv2.erode(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return safe if safe.any() else seed      # a photo of a few rows has no room for the 1 px safety margin


def foreground_matte(photo_bgr: np.ndarray, horizon_frac: float | None = None, sky: np.ndarray | None = None,
                     refine: bool = True) -> np.ndarray:
    """photo_bgr: uint8 HxWx3. horizon_frac: share of the image height above which the sky seed is searched (rows above
    it are mostly sky, skyline objects may poke above; None = 0.7). sky: optional own sure-sky mask (any size, bool / float 0..1 / integer
    0..255, e.g. from a depth model) instead of the built-in seed. -> float32 HxW in [0, 1]: 1 = obstacle, 0 = open sky.
    A photo without any sky seed returns all ones."""
    h, w = photo_bgr.shape[:2]
    f = max(1.0, max(h, w) / WORK)
    hw, hh = max(int(round(w / f)), 2), max(int(round(h / f)), 2)
    small_u8 = cv2.resize(photo_bgr, (hw, hh), interpolation=cv2.INTER_AREA)
    small = small_u8.astype(np.float32)
    if sky is None:
        seed0 = sky_seed(small_u8, horizon_frac)
    else:
        sky_f = np.asarray(sky)
        scale = 255.0 if np.issubdtype(sky_f.dtype, np.integer) else 1.0
        sky_f = sky_f.astype(np.float32) / scale             # integer masks are 0..255, float / bool masks 0..1
        seed0 = cv2.resize(sky_f, (hw, hh), interpolation=cv2.INTER_LINEAR) > 0.99
        seed0 = cv2.erode(seed0.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if seed0.sum() < min(50, 0.25 * hh * hw):                # (a tiny photo cannot reach 50 seed pixels)
        return np.ones((h, w), np.float32)
    seed = seed0.astype(np.float32)

    yy = np.repeat(np.arange(hh, dtype=np.float32)[:, None], hw, 1)
    small_sq = small * small

    def stats(sd):
        """Local sky colour model from the seed pixels: mean + vertical gradient (the sky pales toward the horizon,
        a plain local mean lags behind) and the spread around it; fine scale where there are enough seeds, else coarse."""
        best = None
        # the model is smooth at the blur scale, so each scale is computed on a q times smaller grid (area-averaged
        # moments, blur sigma / q) and upsampled: same result within rounding, ~10x cheaper than full low-res blurs
        for sg, lim, q in ((8.0, 0.1, 2), (32.0, 1e-3, 4)):
            if min(hh, hw) < 32 * q:
                q = 1
            lw, lh = max(hw // q, 1), max(hh // q, 1)

            def g(x, sg=sg, q=q, lw=lw, lh=lh):
                if q > 1:
                    x = cv2.resize(x, (lw, lh), interpolation=cv2.INTER_AREA)
                return cv2.GaussianBlur(x, (0, 0), sg / q)

            def big(x, q=q):
                return cv2.resize(x, (hw, hh), interpolation=cv2.INTER_LINEAR) if q > 1 else x
            sd3, sdy = sd[..., None], sd * yy
            den0 = g(sd)
            den = np.maximum(den0, 1e-6)
            mean = g(small * sd3) / den[..., None]
            ybar = g(sdy) / den
            vary = np.maximum(g(sdy * yy) / den - ybar * ybar, 0.0)
            cov = g(small * sdy[..., None]) / den[..., None] - mean * ybar[..., None]
            slope = cov / (vary + 4.0)[..., None]
            var = g(small_sq * sd3) / den[..., None] - mean * mean - slope * slope * vary[..., None]
            sig = big(np.sqrt(np.maximum(var, 0.0)).max(2))
            pred = big(mean) + np.clip(big(slope) * (yy - big(ybar))[..., None], -40.0, 40.0)
            ok = big(den0) > lim
            if best is None:
                best = [pred, sig, ok]
            else:
                use = ~best[2] & ok
                best[0][use], best[1][use] = pred[use], sig[use]
                best[2] = best[2] | ok
        return best

    blur = cv2.GaussianBlur(small, (0, 0), 0.7)
    for it in range(3):                      # grow the seed into sky-coloured gaps (sky seen through a crown)
        mean, sig, ok = stats(seed)
        if it == 2:
            break
        d = np.abs(blur - mean).max(2)
        like = ok & (d < 4.0 + 1.5 * np.minimum(sig, 12.0))
        seed = np.maximum(seed * (d < 14.0), like).astype(np.float32)

    def up(x):
        return cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    dch = cv2.split(cv2.absdiff(cv2.GaussianBlur(photo_bgr, (0, 0), 0.5).astype(np.float32), up(mean)))
    dfull = cv2.max(cv2.max(dch[0], dch[1]), dch[2])
    lo = 5.0 + 2.5 * np.minimum(up(sig), 12.0)
    a = np.clip((dfull - lo) / RAMP, 0.0, 1.0)
    # at the outline a pixel is a mix of object and sky: alpha = its distance to the sky colour relative to the pure
    # object colour beside it (strongest distance within 3 px), so twigs thinner than a pixel stay partly transparent
    rim = cv2.dilate((a < 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pure = cv2.dilate(dfull, np.ones((7, 7), np.uint8))
    mix = np.clip((dfull - lo) / np.maximum(0.8 * pure - lo, RAMP), 0.0, 1.0)
    a = np.where(rim, np.minimum(a, mix), a)
    a[up(ok) < 0.5] = 1.0                    # no sky anywhere near: solid
    # obstacles stand on the ground: drop everything that floats (clouds, wires, specks) = not connected to the
    # ground rows, or to an object body (3 low-res px inside the non-sky) when an own sky mask was given
    b = cv2.resize((a > 0.3).astype(np.float32), (hw, hh), interpolation=cv2.INTER_AREA) > 0.02
    b = cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8))
    if sky is None:
        body = np.zeros((hh, hw), bool)
        body[ground_row(hh, horizon_frac):] = True
        body &= b > 0
    else:
        body = (cv2.distanceTransform((seed < 0.5).astype(np.uint8), cv2.DIST_L2, 3) >= 3) & (b > 0)
    n, lab = cv2.connectedComponents(b, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[body])] = True
    keep[0] = False
    a *= cv2.resize(keep[lab].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if refine:                               # snap to the photo's edges (guide = grey photo)
        # rows of one constant alpha (pure sky above, solid ground below) come out of the filter unchanged: only the
        # band of rows where alpha varies is filtered, plus 4 r + 1 rows so that band sees its true neighbours
        r = 2
        lo_r, hi_r = a.min(1), a.max(1)
        step = np.concatenate(([False], lo_r[1:] != lo_r[:-1], [False]))          # row differs from the row above
        vary_r = np.flatnonzero((lo_r != hi_r) | step[:-1] | step[1:])
        if len(vary_r):
            r0, r1 = max(int(vary_r[0]) - 4 * r - 1, 0), min(int(vary_r[-1]) + 4 * r + 2, h)
            guide = cv2.cvtColor(photo_bgr[r0:r1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            a[r0:r1] = np.clip(_guided(guide, np.ascontiguousarray(a[r0:r1]), r, 1e-4), 0.0, 1.0)
        a[a < 0.04] = 0.0
        a[a > 0.96] = 1.0
    return np.ascontiguousarray(a, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--horizon", type=float, default=None)
    ap.add_argument("--out", default="matte_overlay.jpg")
    a = ap.parse_args()
    img = cv2.imread(a.photo)
    if img is None:
        raise SystemExit(f"cannot read {a.photo}")
    m = foreground_matte(img, a.horizon)[..., None]
    ov = img * (1 - 0.6 * m) + np.array([0, 0, 255], np.float32) * 0.6 * m
    cv2.imwrite(a.out, ov.astype(np.uint8))
    print(f"obstacle share {float(m.mean()):.3f}, partial-alpha share {float(((m > 0.04) & (m < 0.96)).mean()):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
