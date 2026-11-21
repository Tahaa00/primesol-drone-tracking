"""Scene-mode compositor: drones fly metric 3D paths (synth/path3d.py) through the photo's metric scene (synth/scene.py).

One camera for everything. A world point is projected with the scene camera to scene pixels (the 1920x1080 cover crop),
mapped into PhotoBG's oversized cover image ("big"), then through the per-frame camera (pan, zoom, depth parallax with
the same gain law as the background) and the handheld shake. Pixel size, on-screen speed, haze and motion blur all follow
from the drone's camera depth Zc; there is no separate depth_change knob.

Occlusion is per pixel: visible = drone_alpha * (1 - occluder). occluder = max over obstacles nearer than the drone
(dist_m < Zd) of their soft masks, warped with the exact remap of the background frame (so they move with their own
pixels). At mask edges (0.02 < alpha < 0.9) the metric dist_map refines it: an edge pixel the dist_map puts behind the
drone does not hide it (soft over a few metres); edge pixels without a distance count by their alpha. Branches over a drone hide only the part they cover.

Phone camera (synth/camera_fx.py parameters): exposure blur = line kernel over the shutter time (the closed form of
sub-frame averaging for linear motion), rolling shutter = per-row time offset (drones sampled at their row time, the
frame sheared by the camera's image velocity), sensor noise with camera_fx's shot + read model in a LUT form, PSF and
sharpening, x264 at the sampled CRF.

Per clip extra files: topdown.png, scene_sheet.jpg (copied), scene_track.json (per drone, per frame numbers for
synth/check_scene.py).
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

from synth.path3d import Camera, MIN_DEPTH_M, MIN_HEIGHT_M, plan_path, topdown_map

W, H = 1920, 1080
Z_NEAR, SH_GAMMA = 5.0, 0.7           # PhotoBG's shift-gain law: gain = (5 m / Z) ** 0.7
MIN_Z, MIN_Y = 15.0, 1.4              # legacy framing depth and height above a 1.6 m camera
FULL_HIDE_MAX_S = 1.5


# ---------------------------------------------------------------- scene loading
def load_scene(photo: str | Path, assets: str | Path) -> dict:
    from synth.scene import build_scene
    scene = dict(build_scene(Path(photo), Path(assets)))
    scene["scene_dir"] = str(Path(assets) / "bg_photo_scene")
    return scene


def has_pass_behind_target(scene: dict) -> bool:
    return bool(pass_behind_targets(scene))


def depth_for_scene(scene: dict, photo: str | Path) -> np.ndarray:
    """Relative depth (synth/depth.py convention, 1 = sky) in the photo's own aspect, with the scene's crop replaced by the
    scene's metric dist_map, so the background parallax and the drones' parallax use the same distances."""
    from synth.depth import depth_for_photo, metres_to_rel
    r = np.array(depth_for_photo(photo), np.float32)
    img = cv2.imread(str(photo), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    oh, ow = (img.shape[0] * 8, img.shape[1] * 8) if img is not None else r.shape
    x, y, cw, ch = scene["crop"]
    fx, fy = r.shape[1] / ow, r.shape[0] / oh
    X0, Y0 = int(round(x * fx)), int(round(y * fy))
    X1, Y1 = min(int(round((x + cw) * fx)), r.shape[1]), min(int(round((y + ch) * fy)), r.shape[0])
    dist = np.load(Path(scene["scene_dir"]) / scene["dist_map"]).astype(np.float32)
    rel = metres_to_rel(dist)
    r[Y0:Y1, X0:X1] = cv2.resize(rel, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
    return r


# ---------------------------------------------------------------- geometry: scene px <-> big px <-> output px
class SceneComposer:
    def __init__(self, scene: dict, bg):
        self.scene, self.bg = scene, bg
        self.cam = Camera.from_scene(scene)
        ow, oh, sw, sh, bx0, by0 = bg.cover
        cx0, cy0, cw, ch = scene["crop"]
        # pixel-centre convention of cv2.resize: (dst + 0.5) = (src + 0.5) * scale
        self.ax, self.ay = (sw / ow) / (W / cw), (sh / oh) / (H / ch)
        self.bx = 0.5 * self.ax + cx0 * sw / ow - bx0 - 0.5
        self.by = 0.5 * self.ay + cy0 * sh / oh - by0 - 0.5
        sd = Path(scene["scene_dir"])
        self.obs = []
        for o in scene["obstacles"]:
            m = cv2.imdecode(np.fromfile(sd / o["mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
            if m is None or not m.any():
                continue
            lo = min(float(o.get("dist_range_m", [o["dist_m"]])[0]), float(o["dist_m"]))
            self.obs.append(dict(id=int(o["id"]), type=o["type"], dist=float(o["dist_m"]), lo=lo,
                                 bbox=o["bbox"], mask=m))
        d = np.load(sd / scene["dist_map"]).astype(np.float32)
        self.dist = np.where(np.isfinite(d), d, np.float32(np.inf))      # 960x540, inf = sky / no value
        # scene.py anchors an obstacle's dist_m at its ground contact but leaves dist_map on the global fit, so the two can
        # disagree (measured: a tree at 26 m with pixels at 30-40 m). Rescale each obstacle's pixels to its own dist_m,
        # as scene.py does for dist_range_m.
        for o in self.obs:
            mh = cv2.resize(o["mask"], (self.dist.shape[1], self.dist.shape[0]), interpolation=cv2.INTER_AREA) >= 128
            v = self.dist[mh & np.isfinite(self.dist)]
            o["k"] = float(o["dist"] / np.median(v)) if v.size > 20 and np.median(v) > 0 else 1.0

    # scene px -> big px and back
    def to_big(self, u, v):
        return np.asarray(u) * self.ax + self.bx, np.asarray(v) * self.ay + self.by

    def from_big(self, bx, by):
        return (bx - self.bx) / self.ax, (by - self.by) / self.ay

    @staticmethod
    def gain(z):
        return np.minimum(Z_NEAR / np.maximum(np.asarray(z, float), Z_NEAR), 1.0) ** SH_GAMMA

    def pre_shake(self, k: int, bx, by, z_world):
        """Big px of a point at world depth z -> output px of frame k before the shake (PhotoBG.get's mapping)."""
        bg = self.bg
        k = min(k, bg.n - 1)
        zf = float(bg.zoom[k])
        g = self.gain(z_world)
        gx = zf * (bx - bg.cb[0]) + W / 2 + bg.pan[k][0] + g * bg.par[k][0]
        gy = zf * (by - bg.cb[1]) + H / 2 + bg.pan[k][1] + g * bg.par[k][1]
        return gx, gy

    def screen(self, P, k: int, S: np.ndarray):
        """World point(s) -> final output px (after shake S), camera depth Zc, px per metre at that depth."""
        u, v, zc = self.cam.project(P)
        bx, by = self.to_big(u, v)
        gx, gy = self.pre_shake(k, bx, by, np.asarray(P)[..., 2])
        x = S[0, 0] * gx + S[0, 1] * gy + S[0, 2]
        y = S[1, 0] * gx + S[1, 1] * gy + S[1, 2]
        sc = math.hypot(S[0, 0], S[1, 0]) * float(self.bg.zoom[min(k, self.bg.n - 1)])
        return x, y, zc, self.cam.f_px * self.ax * sc / zc

    def output_camera_scene(self, with_masks: bool = False, margin=(0, 0)) -> dict:
        """Scene dict in frame-0 output px before the shake: camera, and (with_masks) obstacle masks, bboxes and sky mask
        warped into that frame. Paths planned with it stay in the frame the viewer sees (the photo is cropped 1.15x)."""
        bg = self.bg
        mx_, my_ = int(margin[0]), int(margin[1])          # inset: the shake and pans must not push planned points out
        ox, oy = self.bx - bg.cb[0] + W / 2 - mx_, self.by - bg.cb[1] + H / 2 - my_
        Wi, Hi = W - 2 * mx_, H - 2 * my_
        cam = dict(self.scene["camera"])
        cam["f_px"] = float(self.cam.f_px * self.ax)
        cam["cx"] = float(self.cam.cx * self.ax + ox)
        cam["cy"] = float(self.cam.cy * self.ay + oy)
        cam["horizon_y"] = float(self.cam.horizon_y * self.ay + oy)
        out = dict(self.scene, camera=cam, size=[W, H] if not (mx_ or my_) else [Wi, Hi])
        if not with_masks:
            return out
        M = np.float32([[self.ax, 0, ox], [0, self.ay, oy]])
        sd = Path(self.scene["scene_dir"])
        sky = cv2.imdecode(np.fromfile(sd / self.scene["sky_mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
        out["sky_mask"] = cv2.warpAffine(sky, M, (Wi, Hi), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        obs = []
        byid = {o["id"]: o for o in self.obs}
        for o in self.scene["obstacles"]:
            if o["id"] not in byid:
                continue
            m = cv2.warpAffine(byid[o["id"]]["mask"], M, (Wi, Hi), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if not m.any():
                continue
            obs.append(dict(o, mask=m, bbox=list(cv2.boundingRect(np.uint8(m >= 128)))))
        out["obstacles"] = obs
        return out

    # occlusion
    def _scene_coords(self, mx_pre, my_pre):
        """Output px before shake -> scene px, through the background's own displacement maps (bg.mx/bg.my)."""
        bxm = cv2.remap(self.bg.mx, mx_pre, my_pre, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bym = cv2.remap(self.bg.my, mx_pre, my_pre, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        su, sv = self.from_big(bxm, bym)
        return su.astype(np.float32), sv.astype(np.float32)

    def occluder(self, Sinv: np.ndarray, x0: int, y0: int, pw: int, ph: int, z_drone: float):
        """Soft occluder (ph x pw) of everything nearer than z_drone, in final output px at (x0, y0).
        -> (occ, info) with info = dict(core=occ >= 0.995, ids=obstacle id per pixel or -1)."""
        X, Y = np.meshgrid(np.arange(x0, x0 + pw, dtype=np.float32), np.arange(y0, y0 + ph, dtype=np.float32))
        mx = (Sinv[0, 0] * X + Sinv[0, 1] * Y + Sinv[0, 2]).astype(np.float32)
        my = (Sinv[1, 0] * X + Sinv[1, 1] * Y + Sinv[1, 2]).astype(np.float32)
        return self.occluder_pre(mx, my, z_drone)

    def occluder_pre(self, mx, my, z_drone: float):
        su, sv = self._scene_coords(mx, my)
        occ = np.zeros(su.shape, np.float32)
        ids = np.full(su.shape, -1, np.int32)
        u0, u1, v0, v1 = float(su.min()), float(su.max()), float(sv.min()), float(sv.max())
        dpx = None
        soft = max(1.0, 0.05 * z_drone)
        for o in self.obs:
            if o["dist"] >= z_drone:          # obstacle-level order: only obstacles nearer than the drone hide it
                continue
            x, y, w, h = o["bbox"]
            if u1 < x - 2 or u0 > x + w + 2 or v1 < y - 2 or v0 > y + h + 2:
                continue
            m = cv2.remap(o["mask"], su, sv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if not m.any():
                continue
            mf = m.astype(np.float32) / 255.0
            edge = (mf > 0.02) & (mf < 0.9)
            if edge.any():                    # pixel refinement at the edges only: a fringe pixel that the dist_map puts
                if dpx is None:               # behind the drone (sky / far scene seen through branches) does not hide it
                    dpx = cv2.remap(self.dist, (su + 0.5) / 2 - 0.5, (sv + 0.5) / 2 - 0.5, cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_REPLICATE)
                    fin = np.isfinite(dpx)
                wo = np.where(fin, np.clip((z_drone - np.where(fin, dpx, 0) * o["k"]) / soft + 0.5, 0, 1), 1.0)
                mf = np.where(edge, mf * wo, mf)
            ids = np.where(mf > occ, o["id"], ids)
            np.maximum(occ, mf, out=occ)
        ids[occ < 0.05] = -1
        return occ, dict(core=occ >= 0.995, ids=ids)

    def occluder_point(self, x: int, y: int, z: float) -> float:
        """Coverage at one pre-shake output pixel (distractors.py's occluder_fn)."""
        a = np.array([[x]], np.float32), np.array([[y]], np.float32)
        return float(self.occluder_pre(a[0], a[1], z)[0][0, 0])


# ---------------------------------------------------------------- phone finish (camera_fx noise model, LUT form)
class PhoneFinish:
    """Shot + read noise of camera_fx (var = lam_shot * L + lam_read in linear light, L = display ** 2.2) applied in the
    display domain through a 256-entry LUT and a pre-drawn normal bank (camera_fx's per-pixel Poisson draw costs
    ~0.7 s per 1080p frame), then the PSF and unsharp mask with camera_fx's parameters. The photos were already
    developed by a phone or camera, so the PSF is halved and there is no exposure bias or tone curve."""

    def __init__(self, params: dict, rng: np.random.Generator):
        self.p = params
        d = np.arange(256, dtype=np.float64) / 255.0
        L = d ** 2.2
        sig = np.sqrt(params["lam_shot"] * L + params["lam_read"])
        lut = (np.clip(L + sig, 0, None) ** (1 / 2.2) - d) * 255.0                    # 1-sigma step in DN
        self.lut8 = np.clip(np.rint(lut * 16), 0, 255).astype(np.uint8)              # sigma * 16 as uint8 (cv2.LUT)
        self.bank = (rng.standard_normal((H + 64, W + 64, 3), dtype=np.float32) / 16).astype(np.float32)
        self.rng = rng

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        ox, oy = self.rng.integers(0, 64, 2)
        sig = cv2.LUT(frame, self.lut8)
        noise = cv2.multiply(sig, self.bank[oy:oy + H, ox:ox + W], dtype=cv2.CV_32F)
        f = cv2.add(frame, noise, dtype=cv2.CV_8U)                                   # saturating
        s = 0.5 * float(self.p.get("psf_sigma", 0.0))
        if s > 0.2:
            f = cv2.GaussianBlur(f, (0, 0), s)
        r, amt = int(self.p.get("sharpen_radius", 0)), float(self.p.get("sharpen_amount", 0.0))
        if r > 0 and amt > 0:
            low = cv2.GaussianBlur(f, (2 * r + 1, 2 * r + 1), 0)
            f = cv2.addWeighted(f, 1 + amt, low, -amt, 0)
        return f


def rolling_shear(frame: np.ndarray, vx: float, vy: float, readout_frames: float):
    """Rows exposed later see the camera moved by (vx, vy) px/frame * row time: dst(x, y) = src(x - vx*t(y), y - vy*t(y))."""
    if readout_frames <= 0 or max(abs(vx), abs(vy)) * readout_frames < 0.5:
        return frame
    t = (np.arange(H, dtype=np.float32) / H * readout_frames)[:, None]
    mx = np.arange(W, dtype=np.float32)[None, :] - np.float32(vx) * t
    my = np.repeat(np.arange(H, dtype=np.float32)[:, None] - np.float32(vy) * t, W, 1)
    mx = np.broadcast_to(mx, (H, W)).astype(np.float32)
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- drones
class SceneDrone:
    """Attributes render_drone() reads, plus the planned path."""

    def __init__(self, tid, meta, path, wing, mode, target, rng, fps=30, start_frame=0):
        self.id, self.meta, self.path, self.size_m, self.mode, self.target = tid, meta, path, wing, mode, target
        self.start_frame = start_frame
        self.end_frame = start_frame + len(path)
        self.flip = bool(rng.random() < 0.5)
        self.base_rot = float(rng.uniform(-15, 15))
        self.soft = False
        self.labelled = False
        n = len(path)
        # bank tilt from the lateral acceleration of the path (smoothed), like the old model
        if n >= 3:
            acc = np.gradient(np.gradient(path[:, 0]))
            roll = np.clip(acc * fps * fps / 9.81 * 57.3, -25, 25)   # m/frame^2 -> m/s^2 -> deg
            k = np.ones(9) / 9
            self.roll = np.convolve(np.pad(roll, 4, mode="edge"), k, "valid")
        else:
            self.roll = np.zeros(n)
        self.log = []
        self.span = 1.0


    def at(self, t: float) -> np.ndarray:
        """World position at fractional frame t (rolling shutter samples rows later in the frame)."""
        n = len(self.path)
        t = min(max(t - self.start_frame, 0.0), n - 1.0)
        i = int(t)
        j = min(i + 1, n - 1)
        return self.path[i] + (self.path[j] - self.path[i]) * (t - i)


def span_ratio(crop: np.ndarray) -> float:
    """Width of the cut-out's solid matte (the alpha render_drone keeps after tightening) / cut-out width."""
    a = crop[..., 3] if crop.ndim == 3 and crop.shape[2] == 4 else None
    if a is None:
        return 1.0
    cols = np.flatnonzero((a > 0.6 * 255).any(0))
    return float(np.clip((cols[-1] - cols[0] + 1) / a.shape[1], 0.3, 1.0)) if cols.size else 1.0


def _scale_toward_camera(path: np.ndarray, z_target: float, z_min: float = MIN_Z) -> tuple[np.ndarray, float]:
    """Scale a path about the camera (projection unchanged, size scales by 1/s and speed by s) so its median Z is near
    z_target while respecting the requested depth floor and path3d's height limit."""
    zmed = float(np.median(path[:, 2]))
    s = min(1.0, z_target / zmed)
    s = min(1.0, max(s, z_min * 1.001 / float(path[:, 2].min())))
    ymin = float(path[:, 1].min())
    if ymin > MIN_Y:
        s = max(s, MIN_Y * 1.01 / ymin)
    else:
        s = 1.0
    return path * s, s


def pass_behind_targets(scene) -> list[dict]:
    """Obstacles path3d.choose_pass_behind_target accepts (same rule), nearest first."""
    cam = Camera.from_scene(scene)
    out = []
    for o in scene["obstacles"]:
        if o["type"] == "ground" or not 15 <= o["dist_m"] <= 200:
            continue
        x, y, w, h = o["bbox"]
        zc = cam.project(cam._at_world_depth(x + w / 2, y + h / 2, o["dist_m"]))[2]
        if w >= 1.5 * cam.pixel_size(0.6, zc):
            out.append(o)
    return sorted(out, key=lambda o: o["dist_m"])


def pick_target(scene, rng, f_out, wing, min_px=18.0):
    """Nearer obstacles first: the drone behind them must still be >= min_px wide (weights 1 / dist^2)."""
    ts = pass_behind_targets(scene)
    if not ts:
        return None
    ok = [o for o in ts if f_out * wing / (o["dist_m"] + 3.0) >= min_px] or ts[:1]
    w8 = np.array([1.0 / o["dist_m"] ** 2 for o in ok])
    return ok[int(rng.choice(len(ok), p=w8 / w8.sum()))]


def _fallback_free(scene, rng, n, fps, wing, speed, z_want, z_min, z_limit):
    """Retry free flight without the sky and speed constraints."""
    relaxed = dict(scene, sky_mask=None, obstacles=[])
    nearest = min((o["dist_m"] for o in scene["obstacles"] if o["type"] != "ground"), default=math.inf)
    for sp in (min(speed, 2.0), 0.5):
        try:
            path = plan_path(relaxed, rng, max(n, 2), fps, wing, sp, "free", None)
        except ValueError:
            continue
        path, scale = _scale_toward_camera(path, z_want, z_min)
        if path[:, 2].max() < nearest and np.median(path[:, 2]) <= z_limit:
            return path[:n], scale
    return None


def _visible_frames(scene, camera, path, wing, f_out):
    """Count sufficiently large projections clear of the inset and nearer masks."""
    width, height = scene["size"]
    x, y, zc = camera.project(path)
    span = f_out * wing / np.where(zc > 0, zc, np.inf)
    # The planning camera already expresses the clip's margin as an inset.
    visible = (span >= 30) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    for obstacle in scene["obstacles"]:
        mask = obstacle.get("mask")
        if not isinstance(mask, np.ndarray):
            continue
        indices = np.flatnonzero(visible & (path[:, 2] > obstacle["dist_m"]))
        visible[indices] &= mask[y[indices].astype(int), x[indices].astype(int)] < 77
    return np.count_nonzero(visible)


def _foreground_crossing(scene, camera, n, wing, f_out, size_px):
    """A constant-depth crossing inside the inset and in front of scene occluders."""
    width, height = scene["size"]
    nearest = min((o["dist_m"] for o in scene["obstacles"]), default=math.inf)
    span = float(np.clip(size_px, 60, min(130, width / 4, height / 4)))
    z = min(0.9 * nearest, max(MIN_DEPTH_M + 0.1, f_out * wing / span))
    center = camera._at_world_depth(width / 2, height / 3, z)
    center[1] = max(center[1], MIN_HEIGHT_M - camera.h_cam + 0.05)
    _, y, _ = camera.project(center)
    # A close foreground point may have no safe-height projection in this crop.
    # Clamp in image space, then unproject so the height adjustment cannot move it out.
    y = float(np.clip(y, height * 0.2, height * 0.5))
    path = camera._at_world_depth(np.linspace(width * 0.3, width * 0.7, n), y, z)
    _, _, zc = camera.project(path[0])
    return path, span * zc / f_out


def _close_behind_path(scene, rng, frames, fps, wing, f_out, margin):
    """Find a straight entry from a frame edge that ends inside a nearby silhouette."""
    camera = Camera.from_scene(scene)
    width, _ = scene["size"]
    mx, my = margin
    duration = (frames - 1) / fps
    if duration < 2:
        return None
    for target in sorted(scene["obstacles"], key=lambda o: o["dist_m"]):
        z = max(MIN_DEPTH_M + 0.1, target["dist_m"] + 3.1)
        mask = target.get("mask")
        if target["type"] == "ground" or not isinstance(mask, np.ndarray) or f_out * wing / z < 55:
            continue
        core = cv2.distanceTransform(np.uint8(mask >= 230), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ys, xs = np.nonzero(core >= 0.5 * f_out * wing / z + 12)
        if not len(xs):
            continue
        sample = rng.choice(len(xs), size=min(len(xs), 256), replace=False)
        xs, ys = xs[sample], ys[sample]
        ends = camera._at_world_depth(xs, ys, z)
        _, _, zc = camera.project(ends)
        span = f_out * wing / zc
        for edge in rng.permutation(3):
            u = (-mx - 80, width + mx + 80, xs)[edge]
            v = (ys, ys, -my - 80)[edge]
            starts = camera.unproject(u, v, zc)
            speed = np.linalg.norm(ends - starts, axis=1) / duration
            valid = ((speed >= 1.5) & (speed <= 4.0) & (span >= 60) & (span <= 130)
                     & (starts[:, 2] > target["dist_m"] + 1)
                     & (starts[:, 1] + camera.h_cam > MIN_HEIGHT_M)
                     & (ends[:, 1] + camera.h_cam > MIN_HEIGHT_M))
            for i in np.flatnonzero(valid):
                path = np.linspace(starts[i], ends[i], frames)
                x, y, _ = camera.project(path)
                in_view = (x >= -mx) & (x < width + mx) & (y >= -my)
                # Most of the pass must be clear before the terminal occlusion.
                covered = core[np.clip(np.rint(y).astype(int), 0, core.shape[0] - 1),
                               np.clip(np.rint(x).astype(int), 0, width - 1)] > 0
                if np.count_nonzero(in_view & ~covered) >= 2 * fps:
                    return path, int(target["id"])
    return None


def _close_edge_path(scene, rng, frames, fps, wing, f_out, margin):
    """Arc down through the top edge, then climb out at the end of the pass."""
    camera = Camera.from_scene(scene)
    width, height = scene["size"]
    z = max(MIN_DEPTH_M + 0.1, f_out * wing / rng.uniform(105, 120))
    center = camera._at_world_depth(width / 2, min(0.08 * height, camera.horizon_y), z)
    center[1] = max(center[1], MIN_HEIGHT_M - camera.h_cam + 0.05)
    _, low, zc = camera.project(center)
    top = -margin[1]
    # Put 72% of the arc below the frame edge in the nominal view. Leave
    # extra clearance for the cut-out and for the moving camera.
    edge = top - max(115.0, 0.5 * margin[1])
    low = min(low, edge + (top - edge) / (1 - 0.72 ** 2))
    t = np.linspace(-1, 1, frames)
    y = edge + (low - edge) * (1 - t * t)
    path = camera.unproject(width * 0.5, y, zc)
    # Budget the lateral component against the steepest part of the arc.
    duration = max(frames - 1, 1) / fps
    vertical_speed = 4 * abs(low - edge) * zc / (camera.f_px * duration)
    lateral_speed = min(rng.uniform(1.8, 2.15), width * zc / (camera.f_px * duration) * 0.74)
    lateral_speed = max(1.5, min(lateral_speed, math.sqrt(max(1.5 ** 2, 3.95 ** 2 - vertical_speed ** 2))))
    path[:, 0] += rng.choice((-1, 1)) * lateral_speed * duration * t / 2
    return path


def plan_drones(scene, rng, c, n, fps, metas, want_pb, f_out, margin=(0, 0)):
    """Plan one path per drone, with optional short passes for a share of the clip's drones."""
    out = []
    camera = Camera.from_scene(scene)
    required_frames = min(n, max(60, 2 * fps))

    def enough_frames(path, wing):
        return _visible_frames(scene, camera, path, wing, f_out) >= required_frames

    def make_drone(tid, meta, path, wing, mode, target, scale=1.0, start=0):
        if path is None or not enough_frames(path, wing):
            path, wing = _foreground_crossing(scene, camera, n, wing, f_out, c["size_px"])
            mode, target, scale, start = "free", None, 1.0, 0
        drone = SceneDrone(tid, meta, path, wing, mode, target, rng, fps, start_frame=start)
        drone.speed_mps = float(np.median(np.linalg.norm(np.diff(path, axis=0), axis=1)) * fps) if len(path) > 1 else 0.0
        drone.path_scale = scale
        return drone

    lo, hi = c["size_px_range"]
    p_exit = min(1.0, float(c["exit_rate_per_min"]) * c["seconds"] / 60.0)
    close_share = float(np.clip(c.get("close_share", 0.0), 0, 1))
    n_close = int(len(metas) * close_share + 0.5)
    if close_share and len(metas) >= 2:
        n_close = max(1, n_close)
    close_ids = set(sorted(range(len(metas)), key=lambda i: want_pb[i])[:n_close])
    for i, meta in enumerate(metas):
        wing = float(rng.uniform(0.3, 0.6))
        if i in close_ids:
            frames = min(n, int(rng.uniform(3.7, 4.0) * fps))
            start = int(rng.integers(n - frames + 1))
            behind = _close_behind_path(scene, rng, frames, fps, wing, f_out, margin)
            if behind is None:
                path, mode, target_id = _close_edge_path(scene, rng, frames, fps, wing, f_out, margin), "edge_pass", None
            else:
                path, target_id = behind
                mode = "pass_behind"
            out.append(make_drone(i + 1, meta, path, wing, mode, target_id, start=start))
            continue
        speed = float(c["speed_mps"]) * float(rng.uniform(0.6, 1.0))
        modes = (["pass_behind"] if want_pb[i] else []) + (["exit_return"] if rng.random() < p_exit else []) + ["free"]
        # size from the preset's size knob: a path is scaled toward the camera (the screen path stays the same; a
        # pass-behind path stays > 3 m behind its target). Several plans; keep the one whose size is nearest the target.
        s_px = float(np.clip(c["size_px"] * math.exp(rng.uniform(-0.5, 0.5)), lo, hi))
        s_px = min(s_px, 1.25 * meta["w"])            # never draw a cut-out much above its own resolution
        z_want = f_out * wing / s_px
        # A size-matched scene can still use every regular mode, but a distant
        # obstacle is only viable if the resulting drone reaches the size range.
        z_floor = MIN_DEPTH_M if close_share else MIN_Z
        z_limit = f_out * wing / min(lo, s_px) if close_share else math.inf
        best = None
        for m in modes:
            for attempt in range(6):
                try:
                    tgt = pick_target(scene, rng, f_out, wing) if m == "pass_behind" else None
                    if m == "pass_behind":
                        if tgt is None:
                            break
                        if (tgt["dist_m"] + 3.0) * 1.02 > z_limit:
                            continue
                    sp = speed * (1.0 + 0.3 * attempt) if m == "pass_behind" else speed / (1.0 + 0.3 * attempt)
                    p_ = plan_path(scene, rng, n, fps, wing, max(sp, 0.5), m, tgt)
                except ValueError:
                    continue
                zmin = max(z_floor, (float(tgt["dist_m"]) + 3.0) * 1.02) if tgt is not None else z_floor
                p_, sc_ = _scale_toward_camera(p_, z_want, zmin)
                zmed = float(np.median(p_[:, 2]))
                if zmed > z_limit:
                    continue
                err = abs(math.log(zmed / z_want))
                if best is None or err < best[0]:
                    best = (err, p_, sc_, m, tgt)
                if err < 0.3:
                    break
            if best is not None:
                break
        if best is None:
            fallback = _fallback_free(scene, rng, n, fps, wing, speed, z_want, z_floor, z_limit)
            if fallback is None:
                out.append(make_drone(i + 1, meta, None, wing, "free", None))
                continue
            path, scale = fallback
            if close_share:
                # The foreground route can be nearer than planned. Choose a
                # smaller wingspan if needed to fit the clip's size target.
                _, _, zc = camera.project(path)
                wing = max(0.3, min(wing, float(np.median(zc)) * c["size_px"] / f_out))
            best = (0.0, path, scale, "free", None)
        _, path, scale, mode, target = best
        # hover jitter (OU, a few cm) like the old model; keeps the path3d limits
        jit = np.zeros(3)
        js = []
        for _ in range(n):
            jit = 0.92 * jit + rng.normal(0, 0.004, 3)
            js.append(jit.copy())
        path = path + np.array(js)
        out.append(make_drone(i + 1, meta, path, wing, mode, None if target is None else int(target["id"]), scale))
    if metas and not any(enough_frames(drone.path, drone.size_m) for drone in out):
        out[:1] = [make_drone(1, metas[0], None, 0.3, "free", None)]
    return out


# ---------------------------------------------------------------- clip
def pick_scene_photo(assets, job, rng, c):
    """-> (photo meta, force a pass-behind drone). main() pre-assigns photos (each once per run) in job['scene_photo']."""
    if job.get("scene_photo"):
        m = next((p for p in assets.photos if p["path"] == job["scene_photo"]), None)
        if m is not None:
            return m, bool(job.get("scene_force_pb"))
    photos = assets.photo_choices(c["photo_category"])
    return photos[int(rng.integers(len(photos)))], False


def plan_scene_photos(assets, n_clips: int, seed: int, categories, pb_share: float, prefer=()) -> list[tuple[str, bool]]:
    """Assign photos to clips, each photo at most once per run (cycling only when there are more clips than photos).
    The first round(pb_share * n) clips get photos with a pass-behind target (preferred stems first, then round-robin
    over categories); the rest round-robin over the categories of the remaining photos, categories not used yet first."""
    rng = np.random.default_rng(seed + 9173)
    photos = assets.photo_choices(categories)
    if not photos:
        return []
    root = Path(assets.root)
    elig, rest = [], []
    for m in photos:
        try:
            ok = has_pass_behind_target(load_scene(m["path"], root))
        except Exception:
            ok = False
        (elig if ok else rest).append(m)

    def round_robin(ms, used=()):
        by = {}
        for m in ms:
            by.setdefault(Path(m["path"]).stem.split("_")[0], []).append(m)
        for v in by.values():
            rng.shuffle(v)
        keys = sorted(by)
        rng.shuffle(keys)
        keys = [k for k in keys if k not in used] + [k for k in keys if k in used]   # unused categories first
        out = []
        while any(by.values()):
            for k in keys:
                if by[k]:
                    out.append(by[k].pop())
        return out
    pref = [m for s in prefer for m in elig if Path(m["path"]).stem == s]
    elig_o = pref + [m for m in round_robin(elig) if m not in pref]
    n_pb = min(int(round(pb_share * n_clips)), len(elig_o))
    first = elig_o[:n_pb]
    others = round_robin([m for m in photos if m not in first], {Path(m["path"]).stem.split("_")[0] for m in first})
    order = [(m["path"], True) for m in first] + [(m["path"], False) for m in others]
    plan = [order[i % len(order)] for i in range(n_clips)]
    perm = rng.permutation(n_clips)                    # pass-behind clips spread over the run
    return [plan[int(j)] for j in perm]


def make_scene_clip(job: dict, c: dict, assets, rng: np.random.Generator) -> dict:
    from synth import generate as g
    from synth.camera_fx import sample_camera_params

    fps = c["fps"]
    n = int(round(c["seconds"] * fps))
    name = job["name"]
    out = Path(job["out"]) / "clips" / name
    (out / "preview").mkdir(parents=True, exist_ok=True)

    m, force_pb = pick_scene_photo(assets, job, rng, c)
    scene = load_scene(m["path"], assets.root)
    bg = g.PhotoBG(m["path"], n, rng, c["camera_move"], m.get("horizon"), depth=depth_for_scene(scene, m["path"]))
    comp = SceneComposer(scene, bg)
    c["background"], c["background_name"] = "scene", bg.name
    c["photo_category_used"] = m["category"]
    c.pop("depth_change", None)
    cam = sample_camera_params(rng)
    c["camera_fx"] = cam
    c["motion_blur"] = float(cam["shutter_s"] * fps)        # exposure share of the frame time
    readout_frames = cam["readout_ms"] / 1000.0 * fps

    shake, zoom_s = g.fit_shake(g.shake_track(n, c["shake_px"], rng, fps, c["drift_px"], c["roll_deg"],
                                              c["pan_events_per_min"], c["pan_px"]))
    f_out = comp.cam.f_px * comp.ax * zoom_s
    c["f_out_px"] = round(float(f_out), 1)

    # cut-outs (same filters as the 2D mode)
    metas = []
    lookalike = None
    srcs, min_sh = c.get("crop_sources") or [], float(c.get("crop_min_sharpness", 0.0) or 0.0)
    for _ in range(c["n_drones"]):
        tone = "light" if rng.random() < c["light_share"] and assets.crops["light"] else "dark"
        pool = assets.crops[tone] or assets.crops["dark"]
        good = [x for x in pool if (not srcs or any(x["source"].startswith(s_) for s_ in srcs))
                and x["sharpness"] >= min_sh] or pool
        big = [x for x in good if x["w"] >= 0.8 * c["size_px"]] or good
        meta = lookalike if (c["lookalike"] and lookalike) else big[int(rng.integers(len(big)))]
        lookalike = lookalike or meta
        metas.append(meta)
    want_pb = list(c["pass_behind_drones"])
    if force_pb and not any(want_pb):
        want_pb[int(rng.integers(len(want_pb)))] = True
    # plan in the frame the viewer sees, inset by the largest shake / pan / roll excursion
    ex = np.abs(shake[:, :2]).max(0) + np.abs(bg.pan).max(0) + 0.35 * np.abs(bg.par).max(0)
    ex += np.abs(np.radians(shake[:, 2])).max() * np.array([H / 2, W / 2]) + 0.03 * np.array([W, H])
    margin = (float(min(ex[0], 0.15 * W)), float(min(ex[1], 0.15 * H)))
    c["plan_margin_px"] = [round(margin[0]), round(margin[1])]
    pscene = comp.output_camera_scene(with_masks=True, margin=margin)
    c["close_share"] = float(job.get("preset", {}).get("close_share", 0.0))
    drones = plan_drones(pscene, rng, c, n, fps, metas, want_pb, f_out, c["plan_margin_px"])
    cal_frame = np.full((400, 400, 3), 128, np.uint8)
    for d in drones:
        # visible span = width of the gt box (render_drone's tightened matte, alpha > 0.3) / drawn cut-out width,
        # measured by one render at 120 px on a grey frame, so the gt box width follows f * wingspan / Zc
        d.span = span_ratio(assets.crop(d.meta))
        d.labelled = False
        b = g.render_drone(cal_frame.copy(), assets.crop(d.meta), d.meta, 200.0, 200.0, 120.0, d.base_rot, (0.0, 0.0),
                           d, c, 30.0, None, np.random.default_rng(0), lap_ref=None,
                           occ_fn=lambda x0, y0, pw, ph: (np.zeros((ph, pw), np.float32),
                                                          dict(ids=np.full((ph, pw), -1, np.int32),
                                                               core=np.zeros((ph, pw), bool))))
        if b:
            d.span = float(np.clip(b[2] / 120.0, 0.3, 1.2))
        d.labelled = False
    c["n_drones_planned"] = len(drones)
    c["pass_behind_planned"] = sum(d.mode == "pass_behind" for d in drones)

    dists = []
    if c.get("distractors"):
        from synth import distractors as dz
        kinds = dict(bird=dz.Bird, aircraft=dz.Aircraft, insect=dz.Insect, debris=dz.Debris, balloon=dz.BalloonKite)
        dscene = comp.output_camera_scene()
        for k_, p_ in dict(c["distractors"]).items():
            if k_ in kinds and rng.random() < float(p_):
                dists.append(kinds[k_].spawn(rng, dscene, n, fps))
    birds = [g.Bird(rng) for _ in range(c["birds"])] if not dists else []
    wstate: dict = {}
    fin = PhoneFinish(cam, rng)
    vw = g.VideoOut(out / "clip.mp4", fps, job.get("writer", "ffmpeg") == "ffmpeg", crf=int(cam["crf"]))
    gt_lines = []
    yolo_dir = Path(job["out"]) / "yolo"
    preview_at = set(np.linspace(0, n - 1, 10).astype(int).tolist())
    lut = np.clip(np.arange(256) * c["brightness"], 0, 255).astype(np.uint8)
    prev = {}

    def shake_S(k):
        k = min(k, n - 1)
        dx, dy, da = shake[k]
        S = cv2.getRotationMatrix2D((W / 2, H / 2), da, zoom_s)
        S[:, 2] += (dx, dy)
        return S

    def cam_center(k):                                     # image position of a sky point (frame-0 centre) in frame k
        S = shake_S(k)
        k = min(k, n - 1)
        gx, gy = W / 2 + bg.pan[k][0], H / 2 + bg.pan[k][1]
        return np.array([S[0, 0] * gx + S[0, 1] * gy + S[0, 2], S[1, 0] * gx + S[1, 1] * gy + S[1, 2]])

    for k in range(n):
        frame, _ = bg.get(k)
        S = shake_S(k)
        Sinv = cv2.invertAffineTransform(S)
        vcam = cam_center(k + 1) - cam_center(k)           # px per frame
        if dists:                                          # distractors in pre-shake coords: they shake with the scene
            ff = frame.astype(np.float32)
            for o in dists:
                o.draw(ff, k, comp.occluder_point)
            frame = np.clip(ff, 0, 255).astype(np.uint8)
        frame = cv2.warpAffine(frame, S, (W, H), borderMode=cv2.BORDER_REFLECT)
        Lb = float(np.hypot(*vcam)) * c["motion_blur"]     # camera motion during the exposure
        if Lb > 1.2:
            frame = cv2.filter2D(frame, -1, g.line_kernel(Lb, -math.degrees(math.atan2(vcam[1], vcam[0]))))
        frame = cv2.LUT(frame, lut)
        rot = math.degrees(math.atan2(S[1, 0], S[0, 0]))
        for b in birds:
            b.draw(frame, k)
        fb = []
        active = [d for d in drones if d.start_frame <= k < d.end_frame]
        order = sorted(active, key=lambda d: -d.at(k)[2])  # far first
        for d in order:
            x, y, zc, ppm = comp.screen(d.at(k), k, S)
            tau = float(np.clip(y / H, 0, 1)) * readout_frames  # rolling shutter: this row is read later
            if tau > 0:
                x, y, zc, ppm = comp.screen(d.at(k + tau), k, S)
            x, y, zc = float(x), float(y), float(zc)
            wpx = float(ppm) * d.size_m / d.span            # the drone's visible span (not the cut-out canvas) = wingspan
            vel = (x - prev[d.id][0], y - prev[d.id][1]) if d.id in prev else (0.0, 0.0)
            prev[d.id] = (x, y)
            row = dict(k=k + 1, x=round(x, 2), y=round(y, 2), zc=round(zc, 3), wpx=round(wpx, 3), z=round(float(d.at(k)[2]), 3))
            if not (-wpx * 2 < x < W + wpx * 2 and -wpx * 2 < y < H + wpx * 2):
                d.labelled = False
                row.update(in_frame=False)
                d.log.append(row)
                continue

            def occ_fn(x0, y0, pw, ph, _z=float(d.at(k)[2])):
                return comp.occluder(Sinv, x0, y0, pw, ph, _z)
            d.vis_frac, d.occ_id, d.leak, d.px_leak, d.px_vis = 1.0, -1, 0.0, 0.0, 1.0
            box = g.render_drone(frame, assets.crop(d.meta), d.meta, x, y, wpx, d.base_rot + float(d.roll[k - d.start_frame]) - rot,
                                 vel, d, c, zc, None, rng, lap_ref=getattr(bg, "lap_var", None), occ_fn=occ_fn)
            d.labelled = box is not None
            row.update(in_frame=True, vis=round(float(d.vis_frac), 4), occ_id=int(d.occ_id), leak=round(float(d.leak), 4),
                       px_leak=round(float(d.px_leak), 4), px_vis=round(float(d.px_vis), 4))
            if box:
                l_, t_, w_, h_ = box
                sx, sy = vcam * float(np.clip((t_ + h_ / 2) / H, 0, 1)) * readout_frames   # follow the frame shear
                box = (float(np.clip(l_ + sx, 0, W - w_)), float(np.clip(t_ + sy, 0, H - h_)), w_, h_)
                gt_lines.append((k + 1, d.id, *box))
                fb.append((k + 1, d.id, *box))
                row["box"] = [round(v_, 1) for v_ in box]
            d.log.append(row)
        frame = rolling_shear(frame, float(vcam[0]), float(vcam[1]), readout_frames)
        frame = g.weather_layer(frame, c["weather"], k, wstate, rng)
        frame = fin(frame)
        vw.write(frame)
        if (job.get("yolo_every") and k % job["yolo_every"] == 0) or k in preview_at:
            enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, c["jpeg_quality"]])[1]
        if job.get("yolo_every") and k % job["yolo_every"] == 0:
            stem = f"{name}_{k + 1:05d}"
            (yolo_dir / "images" / stem).with_suffix(".jpg").write_bytes(enc.tobytes())
            with open(yolo_dir / "labels" / f"{stem}.txt", "w") as fl:
                for (fr, tid, l, t, w, h) in fb:
                    fl.write(f"{job['yolo_class']} {(l + w / 2) / W:.6f} {(t + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        if k in preview_at:
            pv = frame.copy()
            for (fr, tid, l, t, w, h) in fb:
                cv2.rectangle(pv, (int(l), int(t)), (int(l + w), int(t + h)), (0, 0, 255), 2)
                cv2.putText(pv, str(tid), (int(l), int(t) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(out / "preview" / f"{k + 1:05d}.jpg"), cv2.resize(pv, (960, 540)))
        if job.get("preview_window") and not g.preview_show(frame, fb, c, k):
            break
    vw.release()

    for d in drones:
        # Reuse the out-of-frame state when a pass ends behind an obstacle.
        # check_scene accepts an exit immediately after an occlusion.
        if d.end_frame < n and d.log and d.log[-1]["k"] == d.end_frame:
            d.log.append(dict(k=d.end_frame + 1, in_frame=False))

    # hidden intervals per drone (occlusion only, frame edges excluded): runs with visible share < 0.7
    hidden = []
    for d in drones:
        run = []
        for r in d.log + [dict(in_frame=False)]:
            if r.get("in_frame") and r["vis"] < 0.7:
                run.append(r)
                continue
            if run:
                ids = [x["occ_id"] for x in run if x["occ_id"] >= 0]
                full = [x for x in run if x["vis"] < 0.05]
                hidden.append(dict(id=d.id, from_frame=run[0]["k"], to_frame=run[-1]["k"],
                                   obstacle_id=int(max(set(ids), key=ids.count)) if ids else -1,
                                   min_visible=round(min(x["vis"] for x in run), 3), full_hidden_frames=len(full),
                                   pass_behind=d.mode == "pass_behind", target_id=d.target))
                run = []
    c["hidden_intervals"] = hidden
    c["drones"] = [dict(id=d.id, mode=d.mode, wingspan_m=round(d.size_m, 3), target_id=d.target,
                        segment_frames=[d.start_frame + 1, d.end_frame],
                        speed_mps=round(d.speed_mps, 2), path_scale=round(d.path_scale, 3),
                        z_median_m=round(float(np.median(d.path[:, 2])), 1), crop=d.meta["file"]) for d in drones]
    # dense per-drone fields for synth/grade_clips.py (1-based frames; z_m = depth along the optical axis)
    c["focal_px"] = round(float(f_out), 2)
    for dd, d in zip(c["drones"], drones):
        rows = {r["k"]: r for r in d.log}
        dd["hidden_intervals"] = [dict(from_frame=h["from_frame"], to_frame=h["to_frame"], occluder_id=h["obstacle_id"],
                                       obstacle_id=h["obstacle_id"]) for h in hidden if h["id"] == d.id]
        dd["visibility"] = [dict(in_frame=False) if k not in rows or not rows[k].get("in_frame") else
                            dict(visible_fraction=rows[k]["vis"],
                                 occluder_id=rows[k]["occ_id"] if rows[k]["occ_id"] >= 0 and rows[k]["vis"] < 1 else None)
                            for k in range(1, n + 1)]
        dd["z_m"] = [rows.get(k, {}).get("zc") for k in range(1, n + 1)]
    with open(out / "gt.txt", "w") as fg:
        for (fr, tid, l, t, w, h) in gt_lines:
            fg.write(f"{fr},{tid},{l:.1f},{t:.1f},{w:.1f},{h:.1f},1,1,1\n")
    widths = [x[4] for x in gt_lines]
    c.update(name=name, seed=job["seed"], n_frames=n, gt_rows=len(gt_lines),
             gt_width_median=round(float(np.median(widths)), 1) if widths else 0.0)
    json.dump(c, open(out / "conditions.json", "w"), indent=1, default=float)
    json.dump(dict(fps=fps, f_out_px=float(f_out), photo=scene["photo"],
                   obstacles=[dict(id=o["id"], type=o["type"], dist_m=o["dist"]) for o in comp.obs],
                   drones={str(d.id): dict(mode=d.mode, wingspan_m=d.size_m, span=d.span, target_id=d.target, frames=d.log)
                           for d in drones}),
              open(out / "scene_track.json", "w"), default=float)
    if drones:
        topdown_map(pscene, {d.id: d.path for d in drones}, str(out / "topdown.png"))
    sheet = Path(scene["scene_dir"]) / f"{Path(scene['photo']).stem}_scene_sheet.jpg"
    if not sheet.is_file():
        from synth.scene import build_scene
        build_scene(Path(m["path"]), Path(assets.root), sheet=True)
    if sheet.is_file():
        shutil.copyfile(sheet, out / "scene_sheet.jpg")
    return c
