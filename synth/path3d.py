"""Plan metric drone paths and draw them using the scene camera."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


MIN_DEPTH_M = 5.0
# Real clips: drone width p10/p50/p90 = 46/79/138 px (log-normal, sigma ~0.43).
REAL_WIDTH_PX, REAL_WIDTH_SIGMA = 79.0, 0.43
MAX_DEPTH_M = 250.0
MIN_HEIGHT_M = 3.0
MAX_ACCEL_MPS2 = 12.0
MAX_TURN_RAD_S = np.deg2rad(90)
MAX_HIDDEN_S = 1.5


@dataclass(frozen=True)
class Camera:
    f_px: float
    cx: float
    cy: float
    h_cam: float
    horizon_y: float
    pitch_deg: float

    @classmethod
    def from_scene(cls, scene):
        return cls(**scene["camera"])

    def project(self, P):
        """Return (u, v, camera depth) for a point or an array of points."""
        x, y, z = np.moveaxis(np.asarray(P, dtype=float), -1, 0)
        pitch = np.deg2rad(self.pitch_deg)
        c, s = np.cos(pitch), np.sin(pitch)
        # pitch = atan((cy - horizon_y) / f): a horizontal ray projects to
        # cy - f*tan(pitch), the scene horizon, so the optical axis points
        # pitch degrees BELOW level when the horizon is above the centre.
        yc, zc = c * y + s * z, c * z - s * y
        return self.cx + self.f_px * x / zc, self.cy - self.f_px * yc / zc, zc

    def unproject(self, u, v, Zc):
        """Recover world XYZ from image coordinates and camera depth."""
        u, v, Zc = np.broadcast_arrays(u, v, Zc)
        pitch = np.deg2rad(self.pitch_deg)
        c, s = np.cos(pitch), np.sin(pitch)
        x = (u - self.cx) * Zc / self.f_px
        yc = (self.cy - v) * Zc / self.f_px
        return np.stack((x, c * yc - s * Zc, s * yc + c * Zc), axis=-1)

    def pixel_size(self, width_m, Zc):
        return self.f_px * width_m / np.asarray(Zc)

    def _at_world_depth(self, u, v, z):
        ray = self.unproject(u, v, 1.0)
        return ray * (z / ray[..., 2])[..., None]


def _mask(scene, value):
    """Read a mask array or a filename relative to the optional scene_dir."""
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = Path(scene.get("scene_dir", ".")) / path
        # imdecode also handles non-ASCII paths on Windows.
        value = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if value is None:
            raise ValueError(f"Cannot decode mask {path}")
    width, height = scene["size"]
    value = np.asarray(value)
    if value.shape != (height, width):
        raise ValueError("Scene masks must match the frame size")
    if value.dtype == bool or np.issubdtype(value.dtype, np.floating) and value.max() <= 1:
        value = value.astype(float) * 255
    return value


def choose_pass_behind_target(scene, rng):
    """Return a random eligible obstacle, or None if there are none."""
    camera = Camera.from_scene(scene)
    eligible = []
    for obstacle in scene["obstacles"]:
        dist = obstacle["dist_m"]
        if obstacle["type"] == "ground" or not 15 <= dist <= 200:
            continue
        x, y, w, h = obstacle["bbox"]
        center = camera._at_world_depth(x + w / 2, y + h / 2, dist)
        depth = camera.project(center)[2]
        if w >= 1.5 * camera.pixel_size(0.6, depth):
            eligible.append(obstacle)
    return eligible[rng.integers(len(eligible))] if eligible else None


def _fit_cubic(control, n_frames, length):
    """Sample a cubic Bezier so every frame-to-frame chord has the same length.

    The frame positions span ``length`` in equal straight steps, so the measured
    speed matches the request even when a low frame rate makes the steps long.
    """
    control = np.asarray(control, dtype=float)
    t = np.linspace(0, 1, max(257, 4 * n_frames))[:, None]
    a, b, c, d = control
    dense = (1 - t)**3 * a + 3 * t * (1 - t)**2 * b + 3 * t**2 * (1 - t) * c + t**3 * d
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]

    def sample(arc):
        return np.column_stack([np.interp(arc, distance, axis) for axis in dense.T])

    arc = np.linspace(0, distance[-1], n_frames)
    for _ in range(8):
        chord = np.linalg.norm(np.diff(sample(arc), axis=0), axis=1)
        arc = np.r_[0, np.cumsum(np.diff(arc) / chord)]
        arc *= distance[-1] / arc[-1]
    path = sample(arc)
    chord = np.linalg.norm(np.diff(path, axis=0), axis=1).mean()
    center = control.mean(axis=0)
    return center + (path - center) * (length / (n_frames - 1) / chord)


def _valid(path, camera, fps):
    if (np.any(path[:, 1] + camera.h_cam <= MIN_HEIGHT_M)
            or np.any(path[:, 2] < MIN_DEPTH_M) or np.any(path[:, 2] > MAX_DEPTH_M)):
        return False
    v = np.diff(path, axis=0) * fps
    acceleration = np.linalg.norm(np.diff(v, axis=0), axis=1) * fps
    turns = np.arctan2(np.linalg.norm(np.cross(v[:-1], v[1:]), axis=1),
                       np.sum(v[:-1] * v[1:], axis=1)) * fps
    return np.all(acceleration <= MAX_ACCEL_MPS2) and np.all(turns <= MAX_TURN_RAD_S)


def _sample_depth(rng, camera, wingspan, lowest):
    """Depth that gives the drone an on-screen width like the real clips."""
    width = REAL_WIDTH_PX * np.exp(rng.normal(0, REAL_WIDTH_SIGMA))
    return float(np.clip(camera.f_px * wingspan / width, lowest, MAX_DEPTH_M - 1))


def _in_view(u, v, size):
    width, height = size
    return (u >= 0) & (u < width) & (v >= 0) & (v < height)


def _free(scene, camera, rng, n_frames, fps, speed, length, wingspan):
    width, height = scene["size"]
    sky = _mask(scene, scene.get("sky_mask"))
    if sky is None:
        sky = np.zeros((height, width), dtype=np.uint8)
        sky[:int(np.clip(camera.horizon_y, 0, height))] = 255
        for obstacle in scene["obstacles"]:
            if obstacle["type"] != "ground":
                x, y, w, h = map(int, obstacle["bbox"])
                sky[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 0
    rows, cols = np.where(sky >= 128)
    if not len(rows):
        raise ValueError("The scene has no sky pixels")
    for attempt in range(180):
        i = rng.integers(len(rows))
        # A long path cannot stay in view close to the camera: after failed
        # attempts the nearest allowed depth grows with the path length.
        z = _sample_depth(rng, camera, wingspan, max(MIN_DEPTH_M + 1, length * (0.0, 0.4, 0.8)[attempt // 60]))
        center = camera._at_world_depth(cols[i], rows[i], z)
        direction = np.array([rng.choice((-1, 1)), rng.uniform(-0.12, 0.12),
                              rng.uniform(-0.35, 0.35)])
        bow = min(length * 0.12, MAX_ACCEL_MPS2 * length**2 / (12 * speed**2))
        bend = np.array([0, rng.uniform(-bow, bow), rng.uniform(-bow, bow)])
        control = center + np.outer(np.linspace(-0.5, 0.5, 4), direction) * length
        control[1:3] += bend
        path = _fit_cubic(control, n_frames, length)
        u, v, _ = camera.project(path)
        inside = _in_view(u, v, scene["size"])
        if (inside.mean() >= 0.85
                and np.count_nonzero(sky[v[inside].astype(int), u[inside].astype(int)] >= 128)
                > n_frames / 2 and _valid(path, camera, fps)):
            return path
    raise ValueError("Could not fit a free path at the requested speed and duration")


def _exit_return(scene, camera, rng, n_frames, fps, speed, length, wingspan):
    width, _ = scene["size"]
    # A shallow upward parabola can leave through the top while retaining
    # the full horizontal field for travel and staying above ground.
    curvature = min(MAX_ACCEL_MPS2 / speed**2, MAX_TURN_RAD_S / speed)
    pitch = np.deg2rad(camera.pitch_deg)
    vertical = np.array([0, np.cos(pitch), -np.sin(pitch)])
    for attempt in range(100):
        z = _sample_depth(rng, camera, wingspan, max(MIN_DEPTH_M + 1, length * (0.0, 0.3, 0.6, 0.9)[attempt // 25]))
        center = camera._at_world_depth(rng.uniform(0.2, 0.8) * width, 0, z)
        bow = min(length * rng.uniform(0.12, 0.33), curvature * length**2 / 10)
        control = center + np.outer(bow * np.array([-0.5, 5 / 6, 5 / 6, -0.5]), vertical)
        control[:, 0] += np.linspace(-0.5, 0.5, 4) * length
        path = _fit_cubic(control, n_frames, length)
        if rng.integers(2):
            path = path[::-1].copy()
        u, v, _ = camera.project(path)
        inside = _in_view(u, v, scene["size"])
        if inside[0] and inside[-1] and not inside.all() and _valid(path, camera, fps):
            return path
    raise ValueError("Could not fit an exit and return at the requested speed and duration")


def _max_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return np.max(edges[1::2] - edges[::2], initial=0)


def _crosses_silhouette(alpha, row, u, radius, nearby, fps):
    """Check the drone footprint where distance fields indicate possible overlap."""
    height, width = alpha.shape
    rows = np.arange(max(0, int(np.ceil(row - radius))),
                     min(height, int(np.floor(row + radius)) + 1))
    partial = np.zeros(len(u), dtype=bool)
    hidden = np.zeros_like(partial)
    for i in np.flatnonzero(nearby):
        x = u[i]
        cols = np.arange(max(0, int(np.ceil(x - radius))),
                         min(width, int(np.floor(x + radius)) + 1))
        footprint = (rows[:, None] - row)**2 + (cols - x)**2 <= radius**2
        pixels = alpha[np.ix_(rows, cols)][footprint]
        if pixels.size:
            hidden[i] = np.all(pixels >= 230)
            partial[i] = not hidden[i] and np.any(pixels >= 32)
    if not hidden.any() or _max_run(hidden) / fps > MAX_HIDDEN_S:
        return False
    first, last = np.flatnonzero(hidden)[[0, -1]]
    return (not (partial[0] or hidden[0] or partial[-1] or hidden[-1])
            and partial[:first].any() and partial[last + 1:].any())


def _silhouette(scene, obstacle):
    """Return the obstacle mask, or its filled bounding box when it has none."""
    alpha = _mask(scene, obstacle.get("mask"))
    if alpha is None:
        width, height = scene["size"]
        x, y, w, h = obstacle["bbox"]
        alpha = np.zeros((height, width), dtype=np.uint8)
        alpha[max(0, int(y)):max(0, int(np.ceil(y + h))),
              max(0, int(x)):max(0, int(np.ceil(x + w)))] = 255
    return alpha


def _pass_behind(scene, camera, rng, n_frames, fps, wingspan, length, target):
    own = _silhouette(scene, target)
    nearest = max(MIN_DEPTH_M, target["dist_m"] + 3.01)
    if nearest > MAX_DEPTH_M:
        raise ValueError("The target has no reachable mask core")
    # Include the full depth range and sample different frame phases at the edges.
    depths = np.linspace(nearest, MAX_DEPTH_M, 24)
    # Every other obstacle nearer than the drone hides it too, so the depths
    # are grouped by the set of obstacles in front of them.
    others = sorted(
        (o for o in scene["obstacles"]
         if o["type"] != "ground" and o is not target
         and not ("id" in o and o["id"] == target.get("id"))),
        key=lambda o: o["dist_m"])
    in_front = np.searchsorted([o["dist_m"] for o in others], depths)
    direction = rng.choice((-1, 1))
    counts = np.unique(in_front)
    for count in rng.permutation(counts):
        alpha = own
        for obstacle in others[:count]:
            alpha = np.maximum(alpha, _silhouette(scene, obstacle))
        path = _cross(camera, rng, n_frames, fps, wingspan, length, target, own, alpha,
                      depths[in_front == count])
        if path is not None:
            return path[::direction].copy()
    raise ValueError("Could not cross the target with visible partial occlusion on both edges")


def _cross(camera, rng, n_frames, fps, wingspan, length, target, own, alpha, depths):
    """Find a level crossing of the target behind the combined silhouette ``alpha``."""
    height, width = alpha.shape
    x, y, w, h = target["bbox"]
    left, right = max(0, int(x)), min(width, int(np.ceil(x + w)))
    top, bottom = max(0, int(y)), min(height, int(np.ceil(y + h)))
    core = cv2.distanceTransform((alpha >= 230).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform((alpha < 32).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    rows = np.flatnonzero(np.any(own[top:bottom, left:right] >= 230, axis=1)) + top
    offsets = np.linspace(-0.5, 0.5, n_frames) * length
    phases = np.linspace(-0.5, 0.5, 9)[:, None] * length / (n_frames - 1)
    columns = np.arange(width)
    for row in rng.permutation(rows):
        # Depth, footprint and height depend on the row only, not on the column.
        centers = camera._at_world_depth(camera.cx, row, depths)
        depth = camera.project(centers)[2]
        scale = camera.f_px / depth
        radius = wingspan * scale / 2
        step = scale * length / (n_frames - 1)
        high = centers[:, 1] + camera.h_cam > MIN_HEIGHT_M
        if not high.any():
            continue
        # Each connected branch of the silhouette in this row is its own crossing.
        edges = np.flatnonzero(np.diff(np.r_[False, outside[row] == 0, False]))
        thickest = np.maximum.reduceat(np.r_[core[row], 0], edges)[::2]
        on_target = np.maximum.reduceat(np.r_[own[row], 0], edges)[::2] >= 230
        # Branches too thin to hide the footprint at any depth are dropped at once.
        wide = np.flatnonzero(on_target & (thickest > radius[high].min()))
        own_core = own[row] >= 230
        spans = None
        for branch in rng.permutation(wide):
            start, stop = edges[2 * branch], edges[2 * branch + 1] - 1
            midpoint = (start + stop) / 2
            usable = (high & (stop - start + 2 * radius < length * scale)
                      & (thickest[branch] > radius))
            if not usable.any():
                continue
            if spans is None:
                # A solid span the flight must cross hides the drone for at least
                # span // step frames in every phase, so drop those depths early.
                solid = np.diff(core[row] >= radius[:, None], axis=1,
                                prepend=False, append=False)
                k, edge = np.nonzero(solid)
                spans = k[::2], edge[::2], edge[1::2] - 1
            k, first, last = spans
            half = (length * scale - step) / 2
            too_long = ((last >= midpoint - half[k]) & (first <= midpoint + half[k])
                        & ((last - first) // step[k] > MAX_HIDDEN_S * fps + 1))
            usable[k[too_long]] = False
            for i in rng.permutation(np.flatnonzero(usable)):
                # A straight line is the zero-curvature cubic, already arc-length sampled.
                u = midpoint + scale[i] * (offsets + phases)
                in_frame = (u >= 0) & (u < width)
                hidden = in_frame & (np.interp(u, columns, core[row]) >= radius[i])
                overlap = np.interp(u, columns, outside[row]) < radius[i] + 1
                partial = in_frame & overlap & ~hidden
                # A sampled centre must lie on the requested obstacle's own core,
                # not only on a neighbour merged into the combined silhouette.
                pixel = np.clip(np.rint(u), 0, width - 1).astype(int)
                centred = in_frame & own_core[pixel] & (np.abs(u - pixel) < 0.5)
                candidates = (hidden.any(axis=1) & centred.any(axis=1)
                              & ~overlap[:, 0] & ~overlap[:, -1])
                for p in rng.permutation(np.flatnonzero(candidates)):
                    if _max_run(hidden[p]) / fps > MAX_HIDDEN_S:
                        continue
                    first_hidden, last_hidden = np.flatnonzero(hidden[p])[[0, -1]]
                    if (partial[p, :first_hidden].any() and partial[p, last_hidden + 1:].any()
                            and _crosses_silhouette(alpha, row, u[p], radius[i], overlap[p], fps)):
                        path = camera.unproject(u[p], row, depth[i])
                        # Use the exact world depth even at a depth boundary.
                        path[:, 2] = depths[i]
                        return path
    return None


def plan_path(scene, rng, n_frames, fps, wingspan_m, speed_mps, mode, target_obstacle=None):
    """Return one world XYZ position per frame at the requested speed in m/s."""
    if mode not in {"free", "exit_return", "pass_behind"}:
        raise ValueError(f"Unknown path mode: {mode}")
    if (n_frames < (2 if mode == "free" else 3)
            or not all(np.isfinite(v) and v > 0 for v in (fps, speed_mps, wingspan_m))):
        raise ValueError("Path planning requires enough frames and positive finite flight inputs")
    camera = Camera.from_scene(scene)
    length = (n_frames - 1) * speed_mps / fps
    if mode == "free":
        return _free(scene, camera, rng, n_frames, fps, speed_mps, length, wingspan_m)
    if mode == "exit_return":
        return _exit_return(scene, camera, rng, n_frames, fps, speed_mps, length, wingspan_m)
    target = target_obstacle
    if target is None:
        target = choose_pass_behind_target(scene, rng)
    if target is None:
        raise ValueError("The scene has no eligible pass-behind target")
    return _pass_behind(scene, camera, rng, n_frames, fps, wingspan_m, length, target)

_COLORS = [(240, 205, 83), (122, 223, 124), (156, 125, 255), (86, 184, 250)]


def _plot_paths(paths):
    items = paths.items() if isinstance(paths, Mapping) else enumerate(paths, start=1)
    return list(items)


def _label(image, caption, xy, color=(225, 228, 236)):
    cv2.putText(image, caption, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def _line(image, points, color, thickness=2):
    cv2.polylines(image, [np.rint(points).astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def _topdown(scene, paths):
    camera = Camera.from_scene(scene)
    width, _ = scene["size"]
    canvas = np.full((540, 720, 3), (34, 29, 27), dtype=np.uint8)
    left, right = camera._at_world_depth([0, width], camera.horizon_y, 1)[:, 0]
    far = max([20.0, *(path[:, 2].max() for _, path in paths),
               *(obstacle["dist_m"] for obstacle in scene["obstacles"])]) * 1.08
    segments = []
    for obstacle in scene["obstacles"]:
        x, y, w, h = obstacle["bbox"]
        z = obstacle["dist_m"]
        center_x = camera._at_world_depth(x + w / 2, y + h / 2, z)[0]
        half = obstacle["width_m"] / 2
        segments.append((center_x - half, center_x + half, z))
    extent = max([far * max(abs(left), abs(right)),
                  *(abs(path[:, 0]).max() for _, path in paths),
                  *(max(abs(a), abs(b)) for a, b, _ in segments)])
    scale = min(325 / extent, 435 / far)

    def pixel(x, z):
        return np.column_stack((360 + scale * np.asarray(x), 493 - scale * np.asarray(z)))

    wedge = pixel([left * far, 0, right * far], [far, 0, far])
    cv2.fillConvexPoly(canvas, np.rint(wedge).astype(np.int32), (48, 42, 38), cv2.LINE_AA)
    _line(canvas, wedge, (129, 117, 104), 1)
    for fraction in (0.25, 0.50, 0.75, 1.0):
        z = far * fraction
        _line(canvas, pixel([-extent, extent], [z, z]), (72, 65, 60), 1)
        _label(canvas, f"{z:.0f} m", (18, int(488 - scale * z)))
    for a, b, z in segments:
        _line(canvas, pixel([a, b], [z, z]), (160, 173, 186), 4)
    for i, (path_id, path) in enumerate(paths):
        color = _COLORS[i % len(_COLORS)]
        points = pixel(path[:, 0], path[:, 2])
        _line(canvas, points, color)
        start = tuple(np.rint(points[0]).astype(int))
        cv2.circle(canvas, start, 4, color, -1, cv2.LINE_AA)
        _label(canvas, str(path_id), (start[0] + 6, start[1] - 5), color)
    _label(canvas, "Top-down  /  X-Z", (18, 28))
    _label(canvas, "Camera", (328, 518))
    return canvas


def _write_png(out_png, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {out_png}")
    data.tofile(out_png)


def topdown_map(scene, paths, out_png):
    """Write an X-Z map for an iterable of paths or a mapping from IDs to paths."""
    _write_png(out_png, _topdown(scene, _plot_paths(paths)))


def _frame_plot(scene, paths):
    camera = Camera.from_scene(scene)
    width, height = scene["size"]
    panel = np.full((540, 720, 3), (34, 29, 27), dtype=np.uint8)
    x0, y0, frame_width = 38, 62, 644
    scale = frame_width / width
    frame = panel[y0:y0 + round(height * scale), x0:x0 + frame_width]
    frame[:] = (49, 43, 39)
    for obstacle in scene["obstacles"]:
        alpha = _mask(scene, obstacle.get("mask"))
        if alpha is not None:
            mask = cv2.resize(alpha, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_AREA)
            frame[mask >= 32] = (82, 100, 106)
    _line(frame, [(0, scale * camera.horizon_y), (frame_width, scale * camera.horizon_y)],
          (118, 106, 94), 1)
    for i, (mode, path) in enumerate(paths):
        color = _COLORS[i % len(_COLORS)]
        u, v, _ = camera.project(path)
        _line(frame, np.column_stack((u, v)) * scale, color)
        _label(panel, str(mode), (38 + 214 * i, 483), color)
    cv2.rectangle(panel, (x0 - 1, y0 - 1), (x0 + frame.shape[1], y0 + frame.shape[0]),
                  (118, 106, 94), 1, cv2.LINE_AA)
    _label(panel, "Camera frame  /  projected paths", (18, 28))
    return panel


def _demo(out_png):
    width, height = 1920, 1080
    horizon = 410
    f = (width / 2) / np.tan(np.deg2rad(30))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.array([(800, 475), (830, 240), (900, 170),
                                     (990, 230), (1020, 475)]), 255)
    sky = 255 - mask
    sky[horizon:] = 0
    scene = {
        "size": [width, height],
        "camera": dict(f_px=f, cx=width / 2, cy=height / 2, h_cam=1.6,
                       horizon_y=horizon, pitch_deg=np.rad2deg(np.arctan((height / 2 - horizon) / f))),
        "sky_mask": sky,
        "obstacles": [dict(id=1, type="tree", bbox=[800, 170, 221, 306], dist_m=42,
                           width_m=221 * 42 / f, height_m=306 * 42 / f, mask=mask)],
    }
    rng = np.random.default_rng(21)
    paths = [(mode, plan_path(scene, rng, 180, 30, 0.5, 10, mode))
             for mode in ("free", "exit_return", "pass_behind")]
    _write_png(out_png, np.hstack((_topdown(scene, paths), _frame_plot(scene, paths))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True, metavar="OUT.png")
    _demo(parser.parse_args().demo)


