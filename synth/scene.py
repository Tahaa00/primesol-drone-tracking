"""Build and cache a metric scene for each background photo."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from synth.generate import CX, CY, F_PX, H, W, load_horizons

try:
    from synth.matte import foreground_matte
except ImportError as exc:
    if exc.name != "synth.matte":
        raise
    foreground_matte = None


SIZE = W, H
HALF = W // 2, H // 2
H_CAM = 1.6
MIN_AREA = 0.002
DEPTH_JUMP = 0.25
HINT_DIR = Path(__file__).with_name("scene_hints")
# Above this camera height the flat ground plane under the camera is not
# a usable distance anchor (summit, skyscraper): contacts become estimates.
MAX_ANCHOR_HEIGHT = 40.0


def load_hints(directory=None):
    """Per-photo expert hints from scene_hints/*.yaml, keyed by photo stem."""
    hints = {}
    for path in sorted(Path(directory or HINT_DIR).glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        hints.update({str(k): v for k, v in data.items() if isinstance(v, dict)})
    return hints


def hint_overrides(hint):
    """Return (eye_horizon_frac | None, camera_height_m, usable) for one photo's hint.

    The eye-level horizon (`suggested_horizon_frac`, older files:
    `horizon_frac_suggest`) is used only here. photo_horizons.yaml often
    holds the skyline top and keeps its own meaning for other code.
    """
    hint = hint or {}
    frac = hint.get("suggested_horizon_frac", hint.get("horizon_frac_suggest"))
    height = float(hint.get("camera_height_m") or 1.6)
    return (None if frac is None else float(frac)), height, bool(hint.get("obstacles", True))


def _cover(photo, depth):
    """Use PhotoBG's centred 16:9 cover, without its virtual camera overscan."""
    h, w = photo.shape[:2]
    cw, ch = min(w, h * W // H), min(h, w * H // W)
    x, y = (w - cw) // 2, (h - ch) // 2
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    interpolation = cv2.INTER_AREA if cw >= W else cv2.INTER_CUBIC
    photo = cv2.resize(photo[y:y + ch, x:x + cw], SIZE, interpolation=interpolation)
    depth = cv2.resize(depth[y:y + ch, x:x + cw], SIZE, interpolation=cv2.INTER_LINEAR)
    return photo, depth.astype(np.float32) / 65535, [x, y, cw, ch]


def _ground_distance(rows, horizon, pitch, h_cam=H_CAM):
    """Intersect the image rays with Y = -H_CAM in the level world frame."""
    offset = (rows - CY) / F_PX
    cosine, sine = math.cos(pitch), math.sin(pitch)
    return h_cam * (cosine - offset * sine) / np.maximum((rows - horizon) * cosine / F_PX, 1e-9)


def _fallback_matte(photo, seed):
    """Colour-key the sampled sky and refine alpha with a grayscale guided filter."""
    if not seed.any():
        return np.ones(photo.shape[:2], np.float32)
    colour = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float32)
    sample = colour[seed]
    median = np.median(sample, axis=0)
    spread = np.percentile(np.linalg.norm(sample - median, axis=1), 90)
    delta = np.linalg.norm(colour - median, axis=2)
    alpha = np.clip((delta - max(8, spread)) / 16, 0, 1)
    guide = colour[..., 0] / 255

    def mean(values):
        return cv2.blur(values, (7, 7))

    m, p = mean(guide), mean(alpha)
    a = (mean(guide * alpha) - m * p) / (mean(guide * guide) - m * m + 1e-4)
    return np.clip(mean(a) * guide + mean(p - a * m), 0, 1)


def _alpha(photo, depth, horizon):
    # A depth plateau connected to the top supplies sure-sky samples even
    # when the sky is cloudy or the skyline crosses the curated horizon.
    top = depth[:max(4, min(H // 12, round(horizon * H / 2)))]
    floor = float(np.median(top))
    tolerance = max(3 / 65535, 0.008 * floor)
    plateau = (np.abs(depth - floor) < tolerance).astype(np.uint8)
    _, labels = cv2.connectedComponents(plateau, connectivity=4)
    top_labels = np.unique(labels[:4])
    sky_seed = np.isin(labels, top_labels[top_labels != 0])
    sky_seed[round(min(horizon + 0.14, 1) * H):] = False

    if foreground_matte is None:
        alpha = _fallback_matte(photo, sky_seed)
        alpha[round(horizon * H):] = 1
    else:
        alpha = foreground_matte(photo, horizon, sky=sky_seed) if sky_seed.mean() > 0.01 else (
            foreground_matte(photo, horizon)
        )

    # Recover opaque interiors where the colour key mistakes terrain for sky.
    # Erosion leaves the colour matte in charge of fine silhouette edges.
    near = (depth - floor > max(0.008, 0.20 * floor)).astype(np.float32)
    near = cv2.erode(near, np.ones((9, 9), np.uint8))
    alpha = np.maximum(alpha, cv2.blur(near, (5, 5)))
    alpha[sky_seed] = 0
    return alpha, floor


def _split(foreground, depth):
    """Connect foreground pixels across edges whose relative jump is at most 25%."""
    h, w = foreground.shape
    links = np.zeros((2 * h - 1, 2 * w - 1), np.uint8)
    ridges = np.zeros((h, w), np.uint8)
    # Detect blurred jumps too. Only use locally sharp ridges, so a smooth
    # depth ramp on the ground does not produce a stack of components.
    log_depth = np.log(np.maximum(depth, 4 / 65535))
    for axis, horizontal, target in (
        (1, True, links[::2, 1::2]),
        (0, False, links[1::2, ::2]),
    ):
        ahead = [slice(None), slice(None)]
        behind = ahead.copy()
        ahead[axis], behind[axis] = slice(1, None), slice(None, -1)
        ahead, behind = tuple(ahead), tuple(behind)
        signed = log_depth[ahead] - log_depth[behind]
        delta = np.abs(signed)
        kernel = (13, 1) if horizontal else (1, 13)
        span = np.abs(cv2.boxFilter(signed, -1, kernel, normalize=False))
        baseline = cv2.blur(delta, (25, 1) if horizontal else (1, 25))
        ridge = delta >= cv2.dilate(delta, np.ones((1, 5) if horizontal else (5, 1), np.uint8))
        jump = (delta > math.log1p(DEPTH_JUMP)) | (
            ridge & (span > math.log1p(DEPTH_JUMP)) & (delta > 1.25 * baseline + 0.002)
        )
        inside = foreground[ahead] & foreground[behind]
        ridges[behind] |= jump & inside
        target[:] = inside & ~jump

    # Bridge short gaps in blurred depth outlines. A solid component on
    # either side supplies the ownership for pixels along the outline.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ridges = cv2.morphologyEx(ridges, cv2.MORPH_CLOSE, kernel)
    barrier = cv2.dilate(ridges, np.ones((3, 3), np.uint8)) > 0
    core = foreground & ~barrier
    links[::2, ::2] = core
    links[::2, 1::2] &= core[:, :-1] & core[:, 1:]
    links[1::2, ::2] &= core[:-1] & core[1:]
    _, labels = cv2.connectedComponents(links, connectivity=4, ltype=cv2.CV_32S)
    labels = labels[::2, ::2].copy()
    full = _nearest_regions(labels, labels > 0)
    return np.where(foreground, full, 0)


def _nearest_regions(labels, seeds):
    if not seeds.any():
        return labels
    _, nearest = cv2.distanceTransformWithLabels(
        (~seeds).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(int(nearest.max()) + 1, dtype=np.int32)
    lookup[nearest[seeds]] = labels[seeds]
    return lookup[nearest]


def _merge_small(labels):
    """Assign subthreshold fragments to the nearest surviving region."""
    counts = np.bincount(labels.ravel())
    large = counts >= MIN_AREA * labels.size
    large[0] = False
    seeds = large[labels]
    if not seeds.any():
        return (labels > 0).astype(np.int32)
    return np.where(labels > 0, _nearest_regions(labels, seeds), 0)


def _ground_region(labels, depth, horizon):
    """Find bottom-connected surfaces whose inverse depth grows toward the camera."""
    h, w = labels.shape
    rows = np.arange(h)[:, None]
    below = rows > horizon / 2
    bottom = labels[-1]
    counts = np.bincount(bottom, minlength=int(labels.max()) + 1)
    broad = counts >= 0.45 * w
    broad[0] = False
    candidate = below & broad[labels]
    if not candidate.any():
        return candidate

    # A component with an explicitly depth-separated upper edge can be
    # ground even when the supplied disparity is piecewise constant.
    upper = candidate & ~np.vstack([np.zeros((1, w), bool), candidate[:-1]])
    above = np.vstack([np.zeros((1, w), np.int32), labels[:-1]])
    separate = upper & (above > 0)
    extends_above = np.any(broad[labels] & ~below)
    if not extends_above:
        low, high = np.percentile(depth[candidate], [10, 90])
        flat = high - low <= max(2 / 65535, 0.02 * high)
        if flat or separate.sum() >= 0.20 * w:
            return candidate

    # In continuous disparity fields, fit the bottom part of the surface
    # and follow its depth trend up to the foot of the raised scene.
    y, x = np.nonzero(candidate & (rows >= 0.72 * h))
    if len(y) < w:
        return np.zeros_like(candidate)
    values = depth[y, x]
    fit = np.polynomial.polynomial.polyfit(y[::16], values[::16], 1)
    if fit[1] <= 0:
        return np.zeros_like(candidate)
    pred = fit[0] + fit[1] * rows
    tolerance = max(float(np.median(np.abs(values - (fit[0] + fit[1] * y)))) * 2.5, 0.025)
    surface = candidate & (np.abs(depth - pred) < tolerance) & (pred > 0)
    surface = cv2.morphologyEx(surface.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, connected = cv2.connectedComponents(surface, connectivity=8)
    ids = np.unique(connected[-8:])
    return candidate & np.isin(connected, ids[ids != 0])


def _regions(labels, depth, horizon, pitch, category, floor, h_cam=H_CAM):
    raised = []
    for label in np.unique(labels):
        if label == 0:
            continue
        ys, xs = np.nonzero(labels == label)
        bottom = np.full(labels.shape[1], -1, np.int32)
        np.maximum.at(bottom, xs, ys)
        contact = bottom[bottom >= 0]
        # The median along the lower silhouette ignores individual stray pixels.
        base = int(2 * np.median(contact) + 1)
        rel = float(np.median(depth[ys, xs]))
        kind = {"forest": "tree", "city": "building", "mountains": "hill"}.get(category, "other")
        cols = np.flatnonzero(bottom >= 0)
        next_row = np.minimum(bottom[cols] + 2, labels.shape[0] - 1)
        nearer = (labels[next_row, cols] != 0) & (labels[next_row, cols] != label)
        nearer &= depth[next_row, cols] > (1 + DEPTH_JUMP) * depth[bottom[cols], cols]
        anchor = base > horizon and np.mean(contact >= labels.shape[0] - 2) < 0.10
        anchor &= nearer.mean() < 0.5
        anchor &= h_cam <= MAX_ANCHOR_HEIGHT
        z = float(_ground_distance(base, horizon, pitch, h_cam)) if anchor else None
        # A distant skyline is usually seen behind other objects or on
        # non-level terrain. Its silhouette ends before the true ground contact.
        if (kind == "hill" or (kind == "building" and rel < floor + 0.10)) and z is not None and z < 200:
            z = None
        if kind == "building" and rel > floor + 0.10 and ys.min() * 2 < horizon + H * 0.12:
            kind = "tree"
        raised.append((int(label), kind, base, rel, z))
    return raised


def _distant_reference(regions, labels, category):
    """Provide a weak scale reference for a skyline with no visible footings."""
    if category not in {"city", "mountains"}:
        return None
    kind = "building" if category == "city" else "hill"
    candidates = [r for r in regions if r[1] == kind]
    if not candidates or any(r[4] is not None for r in candidates):
        return None
    for label, _, _, rel, _ in sorted(candidates, key=lambda r: r[3]):
        y = np.nonzero(labels == label)[0]
        height_px = 2 * (y.max() - y.min() + 1)
        if height_px >= 0.035 * H:
            nominal_height, limits = (60, (200, 3000)) if category == "city" else (350, (600, 6000))
            return rel, height_px / F_PX / nominal_height, limits
    return None


def _inverse_fit(anchors, floor, far, reference):
    """Fit metric inverse depth against relative disparity with positive scale."""
    near, inverse = np.asarray(anchors, dtype=np.float64).reshape(-1, 2).T
    far_inverse = 1 / far
    if reference is None and len(near) >= 2 and np.ptp(near) > 0.005:
        slope, shift = np.polyfit(near, inverse, 1)
        if slope > 0 and shift + slope * floor <= 0.015:
            return slope, shift
    # With insufficient independent anchors, use the sky plateau as the
    # far end and estimate only the scale from the available contacts.
    if reference is not None:
        floor, far_inverse, (min_dist, max_dist) = reference
        far_inverse = float(np.clip(far_inverse, 1 / max_dist, 1 / min_dist))
    delta = near - floor
    valid = (delta > 0.004) & (inverse > far_inverse)
    slope = float(np.median((inverse[valid] - far_inverse) / delta[valid])) if valid.any() else 0.15
    return slope, far_inverse - slope * floor


def _depth_layers(labels, metres, ratio=2.0):
    """Split regions whose metric depth spans more than `ratio` (p90/p10).

    The cut is the widest gap of the sorted log-distances, so a near tree and
    a far tower inside one region become two regions. Returns `labels` itself
    when nothing was split.
    """
    out, nxt, changed = labels.copy(), int(labels.max()) + 1, False
    for label in np.unique(labels):
        if label == 0:
            continue
        sel = labels == label
        values = metres[sel]
        values = np.log(values[np.isfinite(values) & (values > 0)])
        if values.size < 2 * MIN_AREA * labels.size:
            continue
        lo, hi = np.percentile(values, [10, 90])
        if hi - lo < math.log(ratio):
            continue
        hist, edges = np.histogram(values, bins=64, range=(lo - 0.1, hi + 0.1))
        cut = edges[1 + int(np.argmin(np.convolve(hist, np.ones(5) / 5, "same")[8:-8])) + 8]
        far = sel & (np.log(np.maximum(metres, 1e-6)) > cut)
        if far.sum() < MIN_AREA * labels.size or (sel & ~far).sum() < MIN_AREA * labels.size:
            continue
        out[far] = nxt
        nxt += 1
        changed = True
    return _merge_small(out) if changed else labels


def _apply_priors(obstacles, hint, category):
    """Replace implausible estimated distances by the hint's distance bands.

    Only obstacles outside [lo/2, 2*hi] of the hint's non-ground distances, or
    typed `ground` although the hint has no ground, are touched. They keep
    their relative-depth order (nearer relative depth -> nearer hint band).
    """
    priors = [o for o in (hint or {}).get("obstacles", []) if o.get("type") != "ground"
              and o.get("approx_dist_m")]
    if not priors:
        return
    mids = sorted(math.sqrt(o["approx_dist_m"][0] * o["approx_dist_m"][1]) for o in priors)
    lo = min(o["approx_dist_m"][0] for o in priors)
    hi = max(o["approx_dist_m"][1] for o in priors)
    has_ground = any(o.get("type") == "ground" for o in hint["obstacles"])
    default = {"forest": "tree", "city": "building", "mountains": "hill"}.get(category, "other")
    bad = []
    for o in obstacles:
        wrong_ground = o["type"] == "ground" and not has_ground
        if o["type"] == "ground" and has_ground:
            continue
        if wrong_ground or not lo / 2 <= o["dist_m"] <= 2 * hi:
            bad.append(o)
    # Place each bad obstacle by its relative-depth rank among ALL raised
    # obstacles, so a lone outlier does not always take the nearest band.
    raised = sorted((o for o in obstacles if o["type"] != "ground" or id(o) in {id(b) for b in bad}),
                    key=lambda o: -(o.get("rel_depth") or 0))
    for o in bad:
        rank = raised.index(o)
        q = rank / max(len(raised) - 1, 1)
        dist = mids[round(q * (len(mids) - 1))]
        if o["type"] == "ground":
            o["type"] = default
        if dist > 1000:
            o["type"] = "hill"
        _, _, w, h = o["bbox"]
        o.update(dist_m=dist, dist_range_m=[dist / 1.5, dist * 1.5], width_m=w * dist / F_PX,
                 height_m=h * dist / F_PX, estimated=True, prior="hint")


def _write_image(path, image):
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"cannot encode {path}")
    path.write_bytes(encoded.tobytes())


def _read_image(path, mode):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), mode)


def _sheet(photo, scene, output):
    img = cv2.resize(photo, HALF, interpolation=cv2.INTER_AREA)
    horizon = round(scene["camera"]["horizon_y"] / 2)
    cv2.line(img, (0, horizon), (HALF[0] - 1, horizon), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "Horizon", (8, min(HALF[1] - 5, max(15, horizon - 6))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    occupied = []
    for obstacle in scene["obstacles"]:
        mask = _read_image(output / obstacle["mask"], cv2.IMREAD_GRAYSCALE)
        core = cv2.resize(mask, HALF, interpolation=cv2.INTER_AREA) >= 128
        contours, _ = cv2.findContours(core.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        colour = (100, 220, 255) if obstacle["estimated"] else (105, 255, 125)
        cv2.drawContours(img, contours, -1, colour, 1, cv2.LINE_AA)
        x, y, w, _ = obstacle["bbox"]
        estimate = "~" if obstacle["estimated"] else ""
        text = (f"{obstacle['type']} {obstacle['id']} | {estimate}{obstacle['dist_m']:.0f} m"
                f" | {obstacle['height_m']:.1f} m tall")
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        px = int(np.clip((x + w / 3) / 2, 3, HALF[0] - tw - 5))
        py = max(th + 6, y // 2)
        for _ in range(len(occupied) + 1):
            if not any(px < rx + rw and rx < px + tw and abs(py - ry) < th + 5
                       for rx, ry, rw in occupied):
                break
            py += th + 5
        py = min(py, HALF[1] - 4)
        occupied.append((px, py, tw))
        cv2.rectangle(img, (px - 2, py - th - 3), (px + tw + 2, py + 3), (27, 29, 31), -1)
        cv2.putText(img, text, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.40, colour, 1, cv2.LINE_AA)
    _write_image(output / (Path(scene["photo"]).stem + "_scene_sheet.jpg"), img)


def build_scene(photo, assets, *, horizon=None, force=False, sheet=False, hints=None):
    """Return a scene dict and cache its arrays and masks next to the JSON."""
    photo, assets = Path(photo), Path(assets)
    stem = photo.stem
    output = assets / "bg_photo_scene"
    cache = output / f"{stem}_scene.json"
    if not force and cache.is_file():
        scene = json.loads(cache.read_text(encoding="utf-8"))
        files = [scene["sky_mask"], scene["dist_map"], *(o["mask"] for o in scene["obstacles"])]
        if all((output / name).is_file() for name in files):
            if sheet:
                x, y, w, h = scene["crop"]
                img = _read_image(photo, cv2.IMREAD_COLOR)[y:y + h, x:x + w]
                _sheet(cv2.resize(img, SIZE), scene, output)
            return scene

    source = assets / "bg_photo_depth" / f"{stem}.png"
    if not source.is_file():
        source = source.with_name(f"{stem}_depth.png")
    depth = _read_image(source, cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(f"expected a single-channel 16-bit depth PNG: {source}")
    img = _read_image(photo, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode photo: {photo}")
    img, depth, crop = _cover(img, depth)
    hint = (load_hints() if hints is None else hints).get(stem)
    eye, h_cam, has_obstacles = hint_overrides(hint)
    horizon_source = "argument"
    if horizon is None:
        horizon, horizon_source = (eye, "hint") if eye is not None else (load_horizons().get(stem), "photo_horizons")
    if horizon is None:
        # Match PhotoBG's fallback to the last mostly-sky row.
        from synth.generate import sky_mask

        horizon_source = "sky_mask"

        sky = sky_mask(img)
        sky_rows = np.flatnonzero(sky.mean(axis=1) > 0.5)
        horizon = float((sky_rows[-1] + 1) / len(sky)) if sky_rows.size else 0.0
    horizon_y = float(horizon * H)
    pitch = math.atan((CY - horizon_y) / F_PX)
    # The matte searches for the skyline, so it keeps the curated skyline row.
    skyline = load_horizons().get(stem, horizon)
    alpha, floor = _alpha(img, depth, skyline)
    rel = cv2.resize(depth, HALF, interpolation=cv2.INTER_AREA)
    foreground = cv2.resize(alpha, HALF, interpolation=cv2.INTER_AREA) >= 0.5
    labels = _merge_small(_split(foreground, rel))
    ground = _ground_region(labels, rel, horizon_y)
    raised = np.where(ground, 0, labels)
    raised = _merge_small(raised)

    category = stem.lower().rsplit("_", 1)[0]
    ground_z = _ground_distance(2 * np.arange(HALF[1]) + 0.5, horizon_y, pitch, h_cam)

    def solve(raised):
        regions = _regions(raised, rel, horizon_y, pitch, category, floor, h_cam)
        anchors = [(r, 1 / z) for _, _, _, r, z in regions if z is not None]
        reference = _distant_reference(regions, raised, category)
        # Use the ground plane as a secondary calibration when there are too
        # few obstacle contacts. Each row contributes one robust sample.
        if category == "mountains" and reference is not None and not anchors:
            # A foreground overlook and the ridges beyond it do not share a
            # level surface. Keep both ends of the unanchored ridge scale distant.
            anchors = [(max(r[3] for r in regions), 1 / 350)]
        elif len(anchors) < 2 and h_cam <= MAX_ANCHOR_HEIGHT:
            for y in np.flatnonzero(ground.sum(axis=1) >= HALF[0] * 0.20)[::24]:
                anchors.append((float(np.median(rel[y, ground[y]])), 1 / ground_z[y]))
        far = {"city": 3000, "mountains": 6000}.get(category, 700)
        slope, shift = _inverse_fit(anchors, floor, far, reference)
        metres = 1 / np.maximum(slope * rel + shift, 1 / far)
        metres[~foreground] = np.inf
        metres[ground] = np.broadcast_to(ground_z[:, None], metres.shape)[ground]
        return regions, metres

    regions, metres = solve(raised)
    # A region that spans very different metric depths (a tower behind a tree)
    # is split into depth layers and solved again.
    layered = _depth_layers(raised, metres)
    if layered is not raised:
        raised = layered
        regions, metres = solve(raised)

    # Transfer region ownership to soft edge pixels without changing the matte.
    ground_label = int(raised.max()) + 1
    owner = cv2.resize(np.where(ground, ground_label, raised).astype(np.float32), SIZE,
                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
    owner = _nearest_regions(owner, owner > 0)

    output.mkdir(parents=True, exist_ok=True)
    sky_name, dist_name = f"{stem}_sky.png", f"{stem}_dist.npy"
    opaque = np.rint(alpha * 255).astype(np.uint8)
    _write_image(output / sky_name, 255 - opaque)
    obstacles, selections = [], []
    if ground.any():
        regions.append((ground_label, "ground", None, None, float(np.median(metres[ground]))))
    for label, kind, base, rel_depth, anchored_z in regions:
        selected = ground if kind == "ground" else raised == label
        selections.append(selected)
        mask = np.where(owner == label, opaque, 0).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(np.uint8(mask >= 128))
        distances = metres[selected]
        dist = float(np.median(distances)) if anchored_z is None else anchored_z
        lo, hi = np.percentile(distances, [10, 90])
        if kind != "ground" and anchored_z is not None:
            # Preserve the fitted relative spread while centring it on the contact.
            lo, hi = np.array([lo, hi]) * (dist / np.median(distances))
        idx = len(obstacles) + 1
        name = f"{stem}_obs{idx:02d}.png"
        _write_image(output / name, mask)
        obstacles.append(dict(id=idx, type=kind, mask=name, bbox=[x, y, w, h], dist_m=dist,
                              dist_range_m=[float(min(lo, dist)), float(max(hi, dist))],
                              width_m=w * dist / F_PX, height_m=h * dist / F_PX,
                              base_y=y + h - 1 if base is None else base, estimated=anchored_z is None, rel_depth=rel_depth))

    _apply_priors(obstacles, hint, category)
    # Keep dist_map consistent with dist_m: rescale each raised obstacle's
    # pixels so their median equals dist_m (relative spread is preserved).
    for o, sel in zip(obstacles, selections):
        if o["type"] == "ground":
            continue
        pixels = metres[sel]
        finite = pixels[np.isfinite(pixels)]
        if finite.size:
            metres[sel] = pixels * (o["dist_m"] / float(np.median(finite)))
            lo, hi = np.percentile(metres[sel], [10, 90])
            o["dist_range_m"] = [float(min(lo, o["dist_m"])), float(max(hi, o["dist_m"]))]
    np.save(output / dist_name, np.minimum(metres, np.finfo(np.float16).max, where=np.isfinite(metres),
                                           out=metres).astype(np.float16))
    scene = dict(photo=photo.name, crop=crop, size=list(SIZE), sky_mask=sky_name, dist_map=dist_name,
                 camera=dict(f_px=F_PX, cx=int(CX), cy=int(CY), h_cam=h_cam, horizon_y=horizon_y,
                             pitch_deg=math.degrees(pitch)), obstacles=obstacles)
    if not has_obstacles:
        scene["obstacles"] = []
    # usable=false: the hint says the photo has no obstacle (pure sky); keep the
    # scene file so consumers can skip it instead of treating it as missing.
    scene["usable"] = bool(has_obstacles)
    scene["horizon_source"] = horizon_source
    if sheet:
        _sheet(img, scene, output)
    cache.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="asset root (default: inferred from --photos)")
    parser.add_argument("--photos", required=True, type=Path, help="directory of background JPGs")
    parser.add_argument("--force", action="store_true", help="rebuild cached scenes")
    parser.add_argument("--sheet", action="store_true", help="write annotated scene sheets")
    args = parser.parse_args()
    assets = args.assets or (args.photos.parent if args.photos.name == "bg_photo" else Path("datasets/synth_assets"))
    photos = sorted(args.photos.glob("*.jpg"))
    if not photos:
        parser.error(f"no JPG photos in {args.photos}")
    for photo in photos:
        scene = build_scene(photo, assets, force=args.force, sheet=args.sheet)
        obstacles = scene["obstacles"]
        estimated = sum(o["estimated"] for o in obstacles)
        print(f"{photo.name}: {len(obstacles)} obstacles, {estimated} estimated", flush=True)


if __name__ == "__main__":
    main()

