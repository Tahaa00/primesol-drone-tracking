"""Still-picture baseline: fill in a table (CSV), get scored pictures, change one variable, compare.

    python -m synth.stills --sheet synth/presets/stills_baseline.csv --assets DIR [--real DIR] \
        [--rows name1,name2] [--out runs/synth/stills/<timestamp>] [--compare OTHER_RUN]

--assets  leak-free scene assets (or env SYNTH_ASSETS). --real  the practice clips folder, one sub-folder per clip with
video.mp4 and gt/gt.txt (or env SYNTH_REAL_DIR); without it there is no real panel and no score.

Per row of the sheet N single frames go through the scene-mode compositor (synth/compose_scene.py: SceneComposer,
plan_drones, PhoneFinish, rolling_shear; synth/distractors.py; synth/camera_fx.py parameters). Each picture is one frame
at a random time of a planned drone flight, so occlusion, size and speed follow the same 3D model as the clips. This file
re-implements only the per-frame body of make_scene_clip (that function renders whole clips and cannot be called for one
frame); the generator modules themselves are unchanged.

Output: <out>/<row>/{images,labels,meta}/<row>_NNN.{jpg,txt,json}, <out>/<row>/sheet.jpg (synthetic frames with boxes, a
label strip each, next to real frames with their gt boxes), <out>/scores.csv and <out>/index.html.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import html
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

W, H = 1920, 1080
BASE_PRESET = "demo"          # synth/presets/demo.yaml: scene mode, practice-like camera
SCORE_PARTS = ("sharpness", "contrast", "size", "colour", "background")


from synth.recipe import (generate_args, row_to_knobs, COLUMNS, ENVIRONMENTS, HAZARD_NAMES, DUSK_GRADE, DUSK_VEIL, PATHS, Hazards, Row,  # noqa: F401
                          map_hazards, parse_list, parse_row, parse_size, read_sheet)

# ----------------------------------------------------------------------------- real frames
def find_real_clips(root):
    root = Path(root)
    if not root.is_dir():
        return []
    cands = [root] if (root / "video.mp4").is_file() else sorted(p for p in root.iterdir() if p.is_dir())
    return [(c.name, c / "video.mp4", c / "gt" / "gt.txt") for c in cands
            if (c / "video.mp4").is_file() and (c / "gt" / "gt.txt").is_file()]


def read_gt(path):
    """frame (0-based) -> list of (x, y, w, h); gt.txt columns: frame (1-based), id, x, y, w, h, ..."""
    out: dict = {}
    for line in Path(path).read_text().splitlines():
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        try:
            f = int(float(p[0])) - 1
            x, y, w, h = (float(v) for v in p[2:6])
        except ValueError:
            continue
        if w > 1 and h > 1:
            out.setdefault(f, []).append((x, y, w, h))
    return out


def load_real_pool(root, per_clip: int = 12) -> list[dict]:
    """Evenly spaced frames that have at least one gt box, per practice clip: dicts clip, frame, image, boxes.
    The video is read once from the start (grab without decoding), which is much faster than seeking."""
    pool = []
    for name, video, gt in find_real_clips(root):
        boxes = read_gt(gt)
        frames = sorted(boxes)
        if not frames:
            continue
        want = sorted({frames[int(i)] for i in np.linspace(0, len(frames) - 1, per_clip)})
        cap = cv2.VideoCapture(str(video))
        short = name.rsplit("_", 1)[-1]
        for f in range(want[-1] + 1):
            if not cap.grab():
                break
            if f in want:
                ok, img = cap.retrieve()
                if ok:
                    pool.append(dict(clip=short, frame=f + 1, image=img, boxes=boxes[f]))
        cap.release()
    return pool


# ----------------------------------------------------------------------------- scoring (grade_clips' per-frame parts)
def frame_stats(image, boxes) -> dict:
    """Per-box drone numbers (sharpness, contrast, size, colour) and per-frame background numbers."""
    from synth.grade_clips import box_crop, light_features
    drone = []
    for (x, y, w, h) in boxes:
        bc = box_crop(image, x, y, w, h)
        if bc is None:
            continue
        crop, box = bc
        lf = light_features(crop, box, None)
        hsv = cv2.cvtColor(crop[box[1]:box[1] + box[3], box[0]:box[0] + box[2]], cv2.COLOR_BGR2HSV)
        drone.append(dict(sharpness=lf["sharp"], contrast=lf["contrast"], size=lf["size"],
                          colour=float(hsv[..., 1].mean()) / 255.0))
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lap = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    bg = dict(bright=float(small.mean()) / 255.0, sat=float(hsv[..., 1].mean()) / 255.0,
              detail=math.log1p(float(lap.var())))
    return dict(drone=drone, bg=bg)


def score_row(synth_stats: list[dict], real_stats: list[dict]) -> dict:
    """Each part: mean over the synthetic samples of grade_clips.score_vs_ref against the real samples (0-100)."""
    from synth.grade_clips import nanmean, score_vs_ref
    out = {}
    rd = [d for s in real_stats for d in s["drone"]]
    sd = [d for s in synth_stats for d in s["drone"]]
    for part in ("sharpness", "contrast", "size", "colour"):
        ref = [d[part] for d in rd]
        out[part] = nanmean([score_vs_ref(d[part], ref) for d in sd]) if ref else float("nan")
    parts = []
    for key in ("bright", "sat", "detail"):
        ref = [s["bg"][key] for s in real_stats]
        parts.append(nanmean([score_vs_ref(s["bg"][key], ref) for s in synth_stats]) if ref else float("nan"))
    out["background"] = nanmean(parts)
    out["total"] = nanmean([out[p] for p in SCORE_PARTS])
    return out


# ----------------------------------------------------------------------------- rendering
class Session:
    """Everything that depends only on (assets, photo): the scene, the oversized background and the composer."""

    def __init__(self, assets, photo_meta: dict, seed: int, camera_move: float):
        from synth import generate as g
        from synth.compose_scene import SceneComposer, depth_for_scene, load_scene
        self.meta = photo_meta
        self.stem = Path(photo_meta["path"]).stem
        self.scene = load_scene(photo_meta["path"], assets.root)
        self.n = 150                                         # 5 s of planned flight; a picture is one frame of it
        rng = np.random.default_rng([seed, _stable(self.stem)])
        self.bg = g.PhotoBG(photo_meta["path"], self.n, rng, camera_move, photo_meta.get("horizon"),
                            depth=depth_for_scene(self.scene, photo_meta["path"]))
        self.comp = SceneComposer(self.scene, self.bg)


def _stable(text: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(text)) % (2 ** 31)


def _preset_for(row: Row) -> dict:
    """demo preset + the same row -> 2d knobs mapping that `python -m synth.recipe --videos` uses (synth/recipe.py)."""
    from synth.generate import load_preset
    g = generate_args(row)
    p = load_preset(BASE_PRESET)
    p.update({k: v for k, v in g["set"].items() if k not in ("weather", "distractors")})
    p.update(g["preset"])
    p.update(seconds=[5, 5], background={"scene": 1.0}, distractors={})     # 5 s of planned flight; hazards via Hazards
    if row.size_px is None:
        p["size_px"] = [30.0, 90.0]                          # replaced from the distance once f_out is known
    return p


def _grade_lut(brightness: float, dusk: bool) -> np.ndarray:
    d = np.arange(256, dtype=np.float32)
    gain = np.array(DUSK_GRADE if dusk else (1, 1, 1), np.float32) * brightness
    return np.clip(d[:, None] * gain[None, :], 0, 255).astype(np.uint8)[:, None, :]      # 256x1x3 for cv2.LUT


def _cross_paths(drones, comp, rng):
    """'crossing': drone 2 flies the mirror image of drone 1, 12 % farther away, so the two pass each other on screen."""
    if len(drones) < 2:
        return
    a, b = drones[0], drones[1]
    path = a.path.copy()
    xm = float(np.median(path[:, 0]))
    path[:, 0] = 2 * xm - path[:, 0]
    path = path * 1.12
    u, v, _ = comp.cam.project(path)
    if np.all((u > 0) & (u < W) & (v > 0) & (v < H)) and path[:, 1].min() + comp.cam.h_cam > 1.0:
        b.path, b.start_frame, b.end_frame, b.mode = path, a.start_frame, a.end_frame, "crossing"
        b.roll = a.roll.copy()
    else:
        a.mode = b.mode = a.mode          # mirror leaves the frame: keep the planned paths


def _relaxed_targets(scene) -> list[dict]:
    """compose_scene.pass_behind_targets with the nearest accepted obstacle at 5 m instead of 15 m: the forest photos only
    have trees at 4-14 m, so with the clip rule no forest photo has a tree to hide behind."""
    from synth.path3d import Camera
    cam = Camera.from_scene(scene)
    out = []
    for o in scene["obstacles"]:
        if o["type"] == "ground" or not 5 <= o["dist_m"] <= 200:
            continue
        x, y, w, h = o["bbox"]
        zc = cam.project(cam._at_world_depth(x + w / 2, y + h / 2, o["dist_m"]))[2]
        if w >= 1.5 * cam.pixel_size(0.6, zc):
            out.append(o)
    return sorted(out, key=lambda o: o["dist_m"])


@contextlib.contextmanager
def relaxed_targets():
    """Wrapper instead of an edit of compose_scene.py: swap its target rule for the duration of the planning."""
    from synth import compose_scene as cs
    orig = cs.pass_behind_targets
    cs.pass_behind_targets = _relaxed_targets
    try:
        yield
    finally:
        cs.pass_behind_targets = orig


def _pick_frame(drones, comp, S0, row: Row, rng, n):
    """A random time along the planned paths; behind_tree rows aim for a random hidden share of the first drone."""
    ks = np.arange(2, n - 2)
    pts = {}
    for d in drones:
        P = np.array([d.at(k) for k in ks])
        xy = np.array([[float(v) for v in comp.screen(P[i], int(k), S0)[:2]] for i, k in enumerate(ks)])
        pts[d.id] = (xy[:, 0], xy[:, 1], P[:, 2])
    ok = np.zeros(len(ks), bool)
    for d in drones:
        x, y, _ = pts[d.id]
        ok |= (x > 40) & (x < W - 40) & (y > 40) & (y < H - 40) & (ks >= d.start_frame) & (ks < d.end_frame)
    cand = ks[ok] if ok.any() else ks
    if "behind_tree" in row.paths:
        d = next((d for d in drones if d.mode == "pass_behind"), drones[0])
        x, y, z = pts[d.id]
        want = rng.uniform(0.0, 0.8)
        best = []
        for i, k in enumerate(ks):
            if not (k in cand):
                continue
            cov = comp.occluder_point(int(np.clip(x[i], 0, W - 1)), int(np.clip(y[i], 0, H - 1)), float(z[i]))
            best.append((abs(cov - want) + 0.001 * rng.random(), int(k)))
        if best:
            best.sort()
            return best[0][1]
    if "crossing" in row.paths and len(drones) >= 2:
        a, b = pts[drones[0].id], pts[drones[1].id]
        gap = np.hypot(a[0] - b[0], a[1] - b[1])
        idx = [i for i, k in enumerate(ks) if k in cand]
        idx.sort(key=lambda i: gap[i])
        return int(ks[idx[int(rng.integers(min(len(idx), 12)))]])
    return int(rng.choice(cand))


def _in_picture(track, k: int) -> bool:
    xy, width, _ = track._project(k)
    return bool(width > 2 and 0 <= xy[0] < W and 0 <= xy[1] < H)


def _rescale_sizes(drones, comp, f_out, rng, lo, hi, mode_skip=("crossing",)):
    """plan_drones can only move a path TOWARD the camera, so small drones (15-30 px) come out too big. Scale each
    path about the camera (screen path unchanged, size x 1/s) to a size drawn from the row's range, within the depth
    floor (15 m), the obstacle it hides behind (+3 m) and the height limit (path3d.MIN_HEIGHT_M)."""
    from synth.path3d import MIN_HEIGHT_M
    cam = comp.cam
    for d in drones:
        if d.mode in mode_skip or d.mode == "edge_pass":
            continue
        zc = cam.project(d.path)[2]
        target = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
        s = f_out * d.size_m / target / float(np.median(zc))
        s_min = 15.0 * 1.001 / float(zc.min())
        if d.mode == "pass_behind" and d.target is not None:
            tz = next((o["dist"] for o in comp.obs if o["id"] == d.target), None)
            if tz:
                s_min = max(s_min, (tz + 3.0) * 1.02 / float(d.path[:, 2].min()))
        ymin, need = float(d.path[:, 1].min()), MIN_HEIGHT_M - cam.h_cam      # height above ground = y + h_cam
        s_min = max(s_min, need * 1.01 / ymin) if ymin > need else max(s_min, 1.0)
        s_max = 60.0 if ymin > 0 else 1.0
        s = float(np.clip(s, s_min, max(s_min, s_max)))
        d.path = d.path * s
        d.path_scale = getattr(d, "path_scale", 1.0) * s


def render_picture(sess: Session, assets, row: Row, hz: Hazards, idx: int) -> dict:
    """One picture of one row -> dict(image BGR, boxes [(l, t, w, h)], meta json dict)."""
    from synth import distractors as dz
    from synth import generate as g
    from synth.camera_fx import sample_camera_params
    from synth.compose_scene import PhoneFinish, plan_drones, rolling_shear

    rng = np.random.default_rng([row.seed, idx, 7])
    comp, bg, n = sess.comp, sess.bg, sess.n
    bg.rng = rng                                                   # per-picture sensor-noise offsets
    preset = _preset_for(row)
    c = g.sample_conditions(preset, rng)
    c.update(hz.cond)
    c["background"], c["photo_category_used"] = "scene", sess.meta["category"]
    c.pop("depth_change", None)
    cam = sample_camera_params(rng)
    if hz.noise != 1.0:
        cam["lam_shot"] *= hz.noise
        cam["lam_read"] *= hz.noise ** 2
    c["camera_fx"] = cam
    if "motion_blur" not in hz.cond:
        c["motion_blur"] = float(cam["shutter_s"] * c["fps"])
    fps = c["fps"]
    readout_frames = cam["readout_ms"] / 1000.0 * fps
    shake, zoom_s = g.fit_shake(g.shake_track(n, c["shake_px"], rng, fps, c["drift_px"], c["roll_deg"],
                                              c["pan_events_per_min"], c["pan_px"]))
    f_out = comp.cam.f_px * comp.ax * zoom_s
    if row.distance_m:                                              # size from the requested distance: px = f * wing / Z
        lo, hi = (f_out * 0.45 / row.distance_m[1], f_out * 0.45 / row.distance_m[0])
        c["size_px_range"] = [lo, hi]
        c["size_px"] = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
    c["f_out_px"] = float(f_out)

    metas, lookalike = [], None
    for _ in range(c["n_drones"]):
        pool = assets.crops["dark"] or assets.crops["light"]
        good = [m for m in pool if m["sharpness"] >= c["crop_min_sharpness"]] or pool
        big = [m for m in good if m["w"] >= 0.8 * c["size_px"]] or good
        meta = lookalike if (c["lookalike"] and lookalike) else big[int(rng.integers(len(big)))]
        lookalike = lookalike or meta
        metas.append(meta)
    want_pb = list(c["pass_behind_drones"])
    ex = np.abs(shake[:, :2]).max(0) + np.abs(bg.pan).max(0) + 0.35 * np.abs(bg.par).max(0)
    ex += np.abs(np.radians(shake[:, 2])).max() * np.array([H / 2, W / 2]) + 0.03 * np.array([W, H])
    margin = (float(min(ex[0], 0.15 * W)), float(min(ex[1], 0.15 * H)))
    pscene = comp.output_camera_scene(with_masks=True, margin=margin)
    c["close_share"] = 0.0
    for _try in range(3):                       # behind_tree: plan again when no drone found a tree to hide behind
        with relaxed_targets():
            drones = plan_drones(pscene, rng, c, n, fps, metas, want_pb, f_out, [round(margin[0]), round(margin[1])])
        if "behind_tree" not in row.paths or any(d.mode == "pass_behind" for d in drones):
            break
    lo_px, hi_px = c["size_px_range"]
    _rescale_sizes(drones, comp, f_out, rng, lo_px, hi_px)
    if "crossing" in row.paths:
        _cross_paths(drones, comp, rng)
    cal = np.full((400, 400, 3), 128, np.uint8)
    from synth.compose_scene import span_ratio
    no_occ = lambda x0, y0, pw, ph: (np.zeros((ph, pw), np.float32),
                                     dict(ids=np.full((ph, pw), -1, np.int32), core=np.zeros((ph, pw), bool)))
    for d in drones:
        d.span = span_ratio(assets.crop(d.meta))
        b = g.render_drone(cal.copy(), assets.crop(d.meta), d.meta, 200.0, 200.0, 120.0, d.base_rot, (0.0, 0.0), d, c,
                           30.0, None, np.random.default_rng(0), lap_ref=None, occ_fn=no_occ)
        if b:
            d.span = float(np.clip(b[2] / 120.0, 0.3, 1.2))
        d.labelled = False

    def shake_S(k):
        dx, dy, da = shake[min(k, n - 1)]
        S = cv2.getRotationMatrix2D((W / 2, H / 2), da, zoom_s)
        S[:, 2] += (dx, dy)
        return S

    def cam_center(k):
        S, kk = shake_S(k), min(k, n - 1)
        gx, gy = W / 2 + bg.pan[kk][0], H / 2 + bg.pan[kk][1]
        return np.array([S[0, 0] * gx + S[0, 1] * gy + S[0, 2], S[1, 0] * gx + S[1, 1] * gy + S[1, 2]])

    k = _pick_frame(drones, comp, np.float64([[1, 0, 0], [0, 1, 0]]), row, rng, n)
    best = None
    for attempt in range(6):                                        # re-pick when no drone is labelled (aim: >= 1)
        out = _render_frame(sess, assets, c, hz, drones, rng, k, shake_S, cam_center, f_out, readout_frames, cam,
                            dz, g, PhoneFinish, rolling_shear)
        if best is None or len(out["boxes"]) > len(best["boxes"]):
            best = out
        if out["boxes"] or ("exit_return" in row.paths and attempt >= 2):
            break
        k = _pick_frame(drones, comp, np.float64([[1, 0, 0], [0, 1, 0]]), row, rng, n)
    best["meta"].update(row=row.name, index=idx, seed=row.seed, photo=sess.stem, environment=row.environment,
                        paths=list(row.paths), hazards=list(row.hazards), n_drones_planned=len(drones),
                        jpeg_quality=int(c["jpeg_quality"]), f_out_px=round(float(f_out), 1),
                        camera=dict(iso=cam["iso"], shutter_s=round(cam["shutter_s"], 5)))
    best["jpeg_quality"] = int(c["jpeg_quality"])
    return best


def _render_frame(sess, assets, c, hz, drones, rng, k, shake_S, cam_center, f_out, readout_frames, cam, dz, g,
                  PhoneFinish, rolling_shear) -> dict:
    comp, bg, n = sess.comp, sess.bg, sess.n
    fps = c["fps"]
    S = shake_S(k)
    Sinv = cv2.invertAffineTransform(S)
    vcam = cam_center(k + 1) - cam_center(k)
    frame, _ = bg.get(k)
    if hz.distractors:
        kinds = dict(bird=dz.Bird, aircraft=dz.Aircraft, insect=dz.Insect)
        dscene = dict(comp.output_camera_scene(), dusk=hz.dusk)
        ff = frame.astype(np.float32)
        for kind, p in hz.distractors.items():
            if rng.random() < p:
                for _ in range(40):                      # spawn until the negative is in the picture at this frame
                    obj = kinds[kind].spawn(rng, dscene, n, fps)
                    if any(_in_picture(t, k) for t in getattr(obj, "members", (obj,))):
                        break
                obj.draw(ff, k, comp.occluder_point)
        frame = np.clip(ff, 0, 255).astype(np.uint8)
    frame = cv2.warpAffine(frame, S, (W, H), borderMode=cv2.BORDER_REFLECT)
    Lb = float(np.hypot(*vcam)) * c["motion_blur"]
    if Lb > 1.2:
        frame = cv2.filter2D(frame, -1, g.line_kernel(Lb, -math.degrees(math.atan2(vcam[1], vcam[0]))))
    frame = cv2.LUT(frame, _grade_lut(c["brightness"], hz.dusk))
    rot = math.degrees(math.atan2(S[1, 0], S[0, 0]))
    boxes, rows = [], []
    active = [d for d in drones if d.start_frame <= k < d.end_frame]
    for d in sorted(active, key=lambda d: -d.at(k)[2]):            # far first
        x, y, zc, ppm = comp.screen(d.at(k), k, S)
        tau = float(np.clip(y / H, 0, 1)) * readout_frames
        if tau > 0:
            x, y, zc, ppm = comp.screen(d.at(k + tau), k, S)
        x, y, zc = float(x), float(y), float(zc)
        px, py, _, _ = comp.screen(d.at(k - 1), k - 1, shake_S(k - 1))
        vel = (x - float(px), y - float(py))
        wpx = float(ppm) * d.size_m / d.span
        info = dict(drone=d.id, mode=d.mode, z_m=round(float(d.at(k)[2]), 1), wpx=round(wpx, 1), in_frame=False)
        if not (-wpx * 2 < x < W + wpx * 2 and -wpx * 2 < y < H + wpx * 2):
            rows.append(info)
            continue

        def occ_fn(x0, y0, pw, ph, _z=float(d.at(k)[2])):
            return comp.occluder(Sinv, x0, y0, pw, ph, _z)
        d.vis_frac, d.occ_id, d.leak, d.px_leak, d.px_vis = 1.0, -1, 0.0, 0.0, 1.0
        box = g.render_drone(frame, assets.crop(d.meta), d.meta, x, y, wpx, d.base_rot + float(d.roll[k - d.start_frame]) - rot,
                             vel, d, c, zc, None, rng, lap_ref=getattr(bg, "lap_var", None), occ_fn=occ_fn)
        info.update(in_frame=True, visible=round(float(d.vis_frac), 3), occluder=int(d.occ_id), labelled=box is not None)
        if box:
            l_, t_, w_, h_ = box
            sx, sy = vcam * float(np.clip((t_ + h_ / 2) / H, 0, 1)) * readout_frames
            box = (float(np.clip(l_ + sx, 0, W - w_)), float(np.clip(t_ + sy, 0, H - h_)), float(w_), float(h_))
            boxes.append(box)
            info.update(box=[round(v, 1) for v in box])
        rows.append(info)
    frame = rolling_shear(frame, float(vcam[0]), float(vcam[1]), readout_frames)
    if hz.veil:
        sky = np.array(DUSK_VEIL if hz.dusk else (214, 205, 196), np.float32)
        frame = (frame * (1 - hz.veil) + sky * hz.veil).astype(np.uint8)
    frame = g.weather_layer(frame, hz.weather or c["weather"], k, {}, rng)
    frame = PhoneFinish(cam, rng)(frame)
    return dict(image=frame, boxes=boxes, meta=dict(frame=int(k), drones=rows))


# ----------------------------------------------------------------------------- strips and sheets
def caption(meta: dict, name_photo: str) -> str:
    """'forest_01 · 2 drones · 38 m · 61 px · behind tree 40 % hidden' for the main (nearest labelled) drone."""
    seen = [d for d in meta["drones"] if d.get("labelled")]
    n = len(seen)
    if not seen:
        return f"{name_photo} · no drone visible"
    main = next((d for d in seen if d["mode"] == "crossing"), None) or min(seen, key=lambda d: d["z_m"])
    tag = {"pass_behind": "behind tree", "exit_return": "exit/return", "crossing": "crossing", "free": "free"}.get(
        main["mode"], main["mode"])
    hidden = round(100 * (1 - main.get("visible", 1.0)))
    tag += f" {hidden} % hidden" if main.get("occluder", -1) >= 0 and hidden > 0 else ""
    return f"{name_photo} · {n} drone{'s' if n != 1 else ''} · {main['z_m']:.0f} m · {main['wpx']:.0f} px · {tag}"


def _tile(img, boxes, text, tw, th, color):
    t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    s = tw / img.shape[1]
    for (x, y, w, h) in boxes:
        cv2.rectangle(t, (int(x * s), int(y * s)), (int((x + w) * s) + 1, int((y + h) * s) + 1), color, 1)
    strip = np.full((22, tw, 3), 24, np.uint8)
    cv2.putText(strip, text[:int(tw / 6.2)], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 228, 236), 1, cv2.LINE_AA)
    return np.vstack([t, strip])


TILE_W, TILE_H = 360, 203
SYNTH_COLOR, REAL_COLOR = (0, 0, 255), (0, 220, 0)


def tile(img, boxes, text, color):
    return _tile(img, boxes, text, TILE_W, TILE_H, color)


def contact_sheet(synth: list, real: list, cols: int = 4) -> np.ndarray:
    """synth, real: lists of tiles (see tile()). Synthetic grid left, real grid right."""
    tw, th = TILE_W, TILE_H

    def grid(tiles):
        rows = int(math.ceil(max(len(tiles), 1) / cols))
        canvas = np.full((rows * (th + 22), cols * tw, 3), 16, np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            canvas[r * (th + 22):(r + 1) * (th + 22), c * tw:(c + 1) * tw] = t
        return canvas
    a, b = grid(synth), grid(real)
    hgt = max(a.shape[0], b.shape[0])
    pad = lambda x: np.vstack([x, np.full((hgt - x.shape[0], x.shape[1], 3), 16, np.uint8)])
    bar = np.full((hgt, 20, 3), 70, np.uint8)
    return np.hstack([pad(a), bar, pad(b)])


# ----------------------------------------------------------------------------- run
def write_picture(out_dir: Path, name: str, idx: int, pic: dict):
    stem = f"{name}_{idx + 1:03d}"
    for sub in ("images", "labels", "meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "images" / f"{stem}.jpg"), pic["image"], [cv2.IMWRITE_JPEG_QUALITY, pic["jpeg_quality"]])
    with open(out_dir / "labels" / f"{stem}.txt", "w") as f:
        for (l, t, w, h) in pic["boxes"]:
            f.write(f"0 {(l + w / 2) / W:.6f} {(t + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
    (out_dir / "meta" / f"{stem}.json").write_text(json.dumps(pic["meta"], indent=1, default=float))


_ASSETS = None


def _init_worker(assets_root):
    global _ASSETS
    from synth.generate import Assets
    _ASSETS = Assets(assets_root)


def render_group(task: dict) -> dict:
    """Worker: the pictures of one row that share one photo. Writes the files, returns tiles, stats and timings."""
    row, assets = task["row"], _ASSETS
    hz = map_hazards(row.hazards)
    t0 = time.process_time()
    sess = Session(assets, task["photo"], row.seed, task["camera_move"])
    rdir = Path(task["out"]) / row.name
    res = []
    for i in task["indices"]:
        pic = render_picture(sess, assets, row, hz, i)
        text = caption(pic["meta"], sess.stem)
        write_picture(rdir, row.name, i, pic)
        res.append(dict(index=i, boxes=len(pic["boxes"]), tile=tile(pic["image"], pic["boxes"], text, SYNTH_COLOR),
                        stats=frame_stats(pic["image"], pic["boxes"])))
    return dict(row=row.name, pictures=res, cpu_s=time.process_time() - t0)


def plan_tasks(assets, row: Row, out: Path, camera_move: float) -> list[dict]:
    """Photo per picture: the row's environment photos in a seeded order (behind_tree: photos with a target first)."""
    photos = assets.photo_choices([row.environment])
    if not photos:
        raise ValueError(f"row {row.name}: no photos for environment '{row.environment}'")
    order = [int(i) for i in np.random.default_rng([row.seed, 11]).permutation(len(photos))]
    if "behind_tree" in row.paths:
        from synth.compose_scene import has_pass_behind_target, load_scene
        with relaxed_targets():
            pref = [i for i in order if has_pass_behind_target(load_scene(photos[i]["path"], assets.root))]
        order = pref if pref else order                    # only photos where a drone can hide
    groups: dict = {}
    for i in range(row.pictures):
        groups.setdefault(order[i % len(order)], []).append(i)
    return [dict(row=row, photo=photos[j], indices=idx, out=str(out), camera_move=camera_move)
            for j, idx in groups.items()]


def finish_row(row: Row, out: Path, parts: list[dict], real_pool: list, wall_s: float) -> dict:
    pics = sorted((p for g in parts for p in g["pictures"]), key=lambda p: p["index"])
    real_tiles = []
    if real_pool:
        pick = np.random.default_rng([row.seed, 13]).choice(len(real_pool), size=min(12, len(real_pool)), replace=False)
        for j in sorted(int(x) for x in pick):
            r = real_pool[j]
            text = f"{r['clip']} f{r['frame']} · {len(r['boxes'])} gt · {np.median([b[2] for b in r['boxes']]):.0f} px"
            real_tiles.append(tile(r["image"], r["boxes"], text, REAL_COLOR))
    cv2.imwrite(str(out / row.name / "sheet.jpg"), contact_sheet([p["tile"] for p in pics], real_tiles),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cpu = sum(g["cpu_s"] for g in parts)
    res = dict(name=row.name, environment=row.environment, drones=row.drones, size=row.size_text,
               path="+".join(row.paths), hazards=";".join(row.hazards) or "none", pictures=row.pictures,
               labelled_boxes=sum(p["boxes"] for p in pics), seconds=round(cpu, 2),
               s_per_picture=round(cpu / row.pictures, 3), wall_s_per_picture=round(wall_s / row.pictures, 3))
    if real_pool:
        res.update({k: round(v, 1) for k, v in score_row([p["stats"] for p in pics],
                                                         [frame_stats(r["image"], r["boxes"]) for r in real_pool]).items()})
    return res


SCORE_COLS = list(SCORE_PARTS) + ["total"]
RESULT_COLS = ["name", "environment", "drones", "size", "path", "hazards", "pictures", "labelled_boxes", "seconds",
               "s_per_picture", "wall_s_per_picture"] + SCORE_COLS


def write_scores(out: Path, results: list[dict]):
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, RESULT_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)


def read_scores(path: Path) -> dict:
    try:
        with open(Path(path) / "scores.csv", newline="") as f:
            return {r["name"]: r for r in csv.DictReader(f)}
    except OSError:
        return {}


def write_index(out: Path, results: list[dict], compare: Path | None = None):
    other = read_scores(compare) if compare else {}
    rel = os.path.relpath(compare, out).replace("\\", "/") if compare else ""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in ["row", "environment", "drones", "size", "path", "hazards"]
                   + SCORE_COLS + ["cpu s/pic", "wall s/pic"])
    body = []
    for r in results:
        o = other.get(r["name"], {})

        def cell(c):
            v = r.get(c, "")
            if v == "" or v is None:
                return "<td>-</td>"
            d = ""
            try:
                if o.get(c) not in (None, ""):
                    diff = float(v) - float(o[c])
                    d = f' <small class="{"up" if diff > 0 else "down"}">({diff:+.1f})</small>'
            except ValueError:
                pass
            return f"<td>{html.escape(str(v))}{d}</td>"
        cells = "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in ("name", "environment", "drones", "size",
                                                                              "path", "hazards"))
        body.append(f"<tr>{cells}{''.join(cell(c) for c in SCORE_COLS)}<td>{r.get('s_per_picture', '')}</td><td>{r.get('wall_s_per_picture', '')}</td></tr>")
    sheets = []
    for r in results:
        pair = f'<img src="{html.escape(r["name"])}/sheet.jpg" alt="{html.escape(r["name"])}">'
        if compare and (compare / r["name"] / "sheet.jpg").is_file():
            pair += (f'<p class="cmp">compare run: {html.escape(compare.name)}</p>'
                     f'<img src="{rel}/{html.escape(r["name"])}/sheet.jpg" alt="compare {html.escape(r["name"])}">')
        sheets.append(f"<h2>{html.escape(r['name'])} &middot; total {r.get('total', '-')}</h2>{pair}")
    page = f"""<!doctype html><meta charset="utf-8"><title>stills {html.escape(out.name)}</title>
<style>body{{font:14px sans-serif;background:#12141a;color:#e1e4ec;margin:16px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}td:first-child,th:first-child{{text-align:left}}
img{{max-width:100%;display:block}}h2{{margin:22px 0 6px}}small.up{{color:#6c6}}small.down{{color:#e66}}.cmp{{color:#999}}</style>
<h1>Still-picture baseline &middot; {html.escape(out.name)}</h1>
<p>Scores 0-100 against the real practice frames (100 = real median); green left = synthetic, green boxes right = real gt.
{('Deltas versus ' + html.escape(compare.name)) if compare else ''}</p>
<table><tr>{head}</tr>{''.join(body)}</table>{''.join(sheets)}"""
    (out / "index.html").write_text(page, encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sheet", required=True)
    p.add_argument("--rows", help="comma list of row names (default: all)")
    p.add_argument("--out", help="output folder (default runs/synth/stills/<timestamp>)")
    p.add_argument("--assets", default=os.environ.get("SYNTH_ASSETS"), help="scene assets dir (or env SYNTH_ASSETS)")
    p.add_argument("--real", default=os.environ.get("SYNTH_REAL_DIR"), help="practice clips dir (or env SYNTH_REAL_DIR)")
    p.add_argument("--compare", help="earlier run folder: shows score deltas and its sheets below")
    p.add_argument("--camera-move", type=float, default=50.0)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="parallel processes (1 = inline)")
    a = p.parse_args(argv)
    if not a.assets:
        sys.exit("--assets (or env SYNTH_ASSETS) is required")
    try:
        rows = read_sheet(a.sheet, a.rows.split(",") if a.rows else None)
    except ValueError as e:
        sys.exit(f"sheet error: {e}")
    out = Path(a.out) if a.out else Path("runs/synth/stills") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    from synth.generate import Assets
    assets = Assets(a.assets)
    real = load_real_pool(a.real) if a.real else []
    if not real:
        print("[warn] no real clips (--real / SYNTH_REAL_DIR): sheets have no real panel and there are no scores", flush=True)
    results = []
    tasks = {r.name: plan_tasks(assets, r, out, a.camera_move) for r in rows}
    flat = [t for r in rows for t in tasks[r.name]]
    t0 = time.time()
    if a.workers > 1 and len(flat) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(flat)), _init_worker, (a.assets,)) as pool:
            done = pool.map(render_group, flat, chunksize=1)
    else:
        _init_worker(a.assets)
        done = [render_group(t) for t in flat]
    wall = time.time() - t0
    n_all = sum(r.pictures for r in rows)
    for r in rows:
        parts = [d for d in done if d["row"] == r.name]
        res = finish_row(r, out, parts, real, wall * r.pictures / n_all)   # wall share by picture count
        results.append(res)
        print(f"{r.name}: {r.pictures} pictures, {res['s_per_picture']} s/picture (cpu), "
              f"{'total ' + str(res['total']) if 'total' in res else 'not scored'}", flush=True)
    print(f"wall {wall:.1f} s for {n_all} pictures = {wall / n_all:.2f} s/picture ({a.workers} workers)", flush=True)
    write_scores(out, results)
    write_index(out, results, Path(a.compare) if a.compare else None)
    print(f"Done: {(out / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
