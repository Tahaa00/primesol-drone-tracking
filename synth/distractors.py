"""Procedural hard negatives rendered through the scene camera.

Spawn with a NumPy Generator and a scene dict (or None for the default 1920×1080
camera). Draw into a floating-point BGR frame in the generator's 0–255 range.
`t` is a zero-based frame index. Drawing mutates pixels and returns no labels.
`occluder_fn(x, y, Z)` samples coverage in [0, 1] at integer pixel coordinates
and the object's forward world distance in metres, as used by scene dist maps.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from synth.path3d import Camera


def _camera(size, horizon):
    w, h = size
    f = w / (2 * np.tan(np.deg2rad(30)))
    pitch = np.rad2deg(np.arctan((h / 2 - horizon) / f))
    return Camera(f, w / 2, h / 2, 1.6, horizon, pitch)


def _setup(scene, n_frames, fps):
    if n_frames < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("n_frames and fps must be positive")
    if scene is None:
        size = (1920, 1080)
        camera = _camera(size, size[1] / 2)
    else:
        camera = Camera.from_scene(scene)
        size = scene.get("size", (2 * camera.cx, 2 * camera.cy))
    return camera, size, np.arange(n_frames) / fps


def _anchor(rng, camera, size, depth):
    w, h = size
    lower_sky = np.clip(camera.horizon_y, 0.20 * h, 0.95 * h)
    return camera.unproject(rng.uniform(0.28, 0.72) * w,
                            rng.uniform(0.20, 0.68) * lower_sky, depth)


def _drift(rng, center, seconds, velocity, sway, rates):
    """Sample smooth 3D motion around the clip midpoint, in metres."""
    elapsed = (seconds - seconds[-1] / 2)[:, None]
    phase = rng.uniform(0, 2 * np.pi, 3)
    return center + elapsed * velocity + np.sin(2 * np.pi * elapsed * rates + phase) * sway


def _bounds(frame, low, high):
    x0, y0 = np.maximum(0, np.floor(low).astype(int))
    x1, y1 = np.minimum(frame.shape[1::-1], np.ceil(high).astype(int) + 1)
    return x0, y0, x1, y1


def _blend(frame, box, alpha, color, z, occluder_fn):
    x0, y0, x1, y1 = box
    if occluder_fn is not None:
        rows, cols = np.nonzero(alpha)
        coverage = np.fromiter(
            (occluder_fn(int(x0 + x), int(y0 + y), float(z)) for y, x in zip(rows, cols)),
            dtype=np.float32, count=len(rows),
        )
        alpha[rows, cols] *= 1 - np.clip(coverage, 0, 1)
    roi = frame[y0:y1, x0:x1]
    roi += (np.asarray(color, dtype=frame.dtype) - roi) * alpha[..., None]


def _silhouette(frame, xy, width, polygons, color, z, occluder_fn, opacity=1.0):
    if not 0 < width < np.inf:
        return
    vertices = [xy + width * polygon for polygon in polygons]
    points = np.concatenate(vertices)
    box = _bounds(frame, points.min(axis=0) - 1, points.max(axis=0) + 1)
    x0, y0, x1, y1 = box
    if x0 >= x1 or y0 >= y1:
        return

    # Supersample the footprint only, so even the 2–8 px silhouettes have soft edges.
    scale = 4
    shape = (x1 - x0, y1 - y0)
    mask = np.zeros((shape[1] * scale, shape[0] * scale), np.uint8)
    for polygon in vertices:
        subpixels = ((polygon - (x0, y0) + 0.5) * scale - 0.5) * 256
        cv2.fillPoly(mask, [np.rint(subpixels).astype(np.int32)], 255, shift=8)
    alpha = cv2.resize(mask, shape, interpolation=cv2.INTER_AREA).astype(np.float32)
    _blend(frame, box, alpha * (opacity / 255), color, z, occluder_fn)


def _spot(frame, xy, width, ratio, angle, color, opacity, z, occluder_fn):
    """Draw a defocused spot with the given full width at half maximum."""
    if not 0 < width < np.inf:
        return
    sigma = width / np.sqrt(8 * np.log(2))
    box = _bounds(frame, xy - 3 * sigma, xy + 3 * sigma)
    x0, y0, x1, y1 = box
    if x0 >= x1 or y0 >= y1:
        return
    x, y = np.arange(x0, x1) - xy[0], np.arange(y0, y1)[:, None] - xy[1]
    c, s = np.cos(angle), np.sin(angle)
    along, across = c * x + s * y, c * y - s * x
    radius2 = (along / sigma)**2 + (across / (sigma * ratio))**2
    alpha = (opacity * np.exp(-0.5 * radius2) * (radius2 <= 9)).astype(np.float32)
    _blend(frame, box, alpha, color, z, occluder_fn)


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])  # For row-vector vertices in image space.


@dataclass
class _Track:
    camera: Camera
    path: np.ndarray
    fps: float
    width_m: float

    def _project(self, t):
        u, v, depth = self.camera.project(self.path[t])
        # At or behind the camera plane the projection mirrors; zero width draws nothing.
        width = self.camera.pixel_size(self.width_m, depth) if depth > 0 else 0.0
        return np.array([u, v]), width, self.path[t, 2]


# One half-wing per species. X is span, Y runs from beak to tail. The
# crow's separated primaries, gull's elbow and swift's swept tips survive
# foreshortening better than details painted inside the silhouette.
_WINGS = {
    "crow": np.array([
        (.032, -.084), (.15, -.114), (.27, -.095), (.42, -.084), (.49, -.077),
        (.50, -.045), (.407, -.03), (.489, -.006), (.492, .017), (.399, .017),
        (.457, .052), (.454, .072), (.376, .062), (.409, .104), (.385, .114),
        (.306, .077), (.257, .119), (.15, .107), (.030, .061),
    ]),
    "gull": np.array([
        (.029, -.069), (.139, -.105), (.219, -.173), (.288, -.178), (.400, -.123),
        (.50, -.045), (.484, -.033), (.407, -.051), (.435, -.017), (.335, -.044),
        (.258, -.066), (.177, .013), (.113, .061), (.029, .057),
    ]),
    "swift": np.array([
        (.024, -.081), (.149, -.112), (.239, -.094), (.32, -.037), (.418, .066),
        (.50, .186), (.419, .133), (.292, .060), (.212, .025), (.14, .025),
        (.081, .065), (.024, .071),
    ]),
}
_BODIES = {
    "crow": np.array([
        (0, -.218), (.029, -.177), (.044, -.166), (.055, -.117), (.070, -.064),
        (.065, .032), (.038, .105), (.070, .204), (.039, .226), (-.039, .226),
        (-.070, .204), (-.038, .105), (-.065, .032), (-.070, -.064),
        (-.055, -.117), (-.044, -.166), (-.029, -.177),
    ]),
    "gull": np.array([
        (0, -.213), (.023, -.172), (.042, -.161), (.043, -.113), (.062, -.045),
        (.055, .043), (.028, .108), (.053, .191), (-.053, .191), (-.028, .108),
        (-.055, .043), (-.062, -.045), (-.043, -.113), (-.042, -.161), (-.023, -.172),
    ]),
    "swift": np.array([
        (0, -.174), (.032, -.151), (.047, -.083), (.053, .018), (.024, .088),
        (.050, .208), (0, .151), (-.050, .208), (-.024, .088), (-.053, .018),
        (-.047, -.083), (-.032, -.151),
    ]),
}
_BIRD_STYLE = {
    "crow": ((.72, 1.05), (7, 13), (3.8, 5.8), (44, 41, 39)),
    "gull": ((.85, 1.5), (6, 12), (3, 4.8), (94, 88, 83)),
    "swift": ((.2, .44), (9, 17), (6, 8), (54, 49, 46)),
}


@dataclass
class _Bird(_Track):
    species: str
    beat_hz: float
    phase: float
    glide_period: float
    glide_offset: float
    heading: float
    color: tuple[int, int, int]

    def _pose(self, seconds):
        glide_cycle = (seconds / self.glide_period + self.glide_offset) % 1
        effort = np.clip((0.78 - glide_cycle) / 0.12, 0, 1) * min(glide_cycle / 0.08, 1)
        beat = 2 * np.pi * self.beat_hz * seconds + self.phase
        bank = 0.16 * np.sin(2.7 * seconds + self.phase)
        wings = []
        for side in (-1, 1):
            x, y = _WINGS[self.species].T
            span = x - x[0]
            # The hand lags the shoulder and sweeps back as the wing folds.
            hand = np.clip((x - .22) / .28, 0, 1)
            angle = .10 + side * bank + effort * (.94 - .14 * hand) * np.sin(beat - .52 * hand)
            projected_x = x[0] + span * np.cos(angle)
            projected_y = .80 * y - .70 * span * np.sin(angle) + .14 * hand * np.sin(angle)**2
            wings.append(np.column_stack((side * projected_x, projected_y)))
        rotation = _rotation(self.heading + bank)
        return [poly @ rotation for poly in [_BODIES[self.species] * (1, .80), *wings]]

    def draw(self, frame, t, occluder_fn):
        xy, width, z = self._project(t)
        _silhouette(frame, xy, width, self._pose(t / self.fps), self.color, z, occluder_fn)


@dataclass
class Bird:
    """A single bird or a flock of 1–8, with independent wingbeat phases."""

    members: tuple[_Bird, ...]

    @classmethod
    def spawn(cls, rng, scene_or_none, n_frames, fps):
        camera, size, seconds = _setup(scene_or_none, n_frames, fps)
        species = rng.choice(tuple(_BIRD_STYLE))
        span_range, speed_range, beat_range, color = _BIRD_STYLE[species]
        span = rng.uniform(*span_range)
        depth = camera.f_px * span / rng.uniform(14, 36)
        center = _anchor(rng, camera, size, depth)
        side = rng.choice((-1, 1))
        velocity = np.array([side * rng.uniform(*speed_range), rng.uniform(-.5, .5), 0])
        path = _drift(rng, center, seconds, velocity, [.6, .55, .08 * depth], [.23, .37, .18])
        members = []
        for i in range(1 if rng.random() < .55 else rng.integers(2, 9)):
            # Stagger the flock along the travel direction with lateral spread.
            offset = span * np.array([-side * i * 1.55, rng.uniform(-1.4, 1.4), rng.uniform(-1.6, 1.6)])
            course = _drift(rng, offset, seconds, np.zeros(3), span * np.array([.23, .28, .27]), .43)
            members.append(_Bird(
                camera, path + course, fps, np.clip(span * rng.uniform(.88, 1.12), .2, 1.5),
                species, rng.uniform(*beat_range), rng.uniform(0, 2 * np.pi),
                rng.uniform(1.2, 2.9), rng.uniform(.10, .50), side * rng.uniform(.57, 1.06), color,
            ))
        return cls(tuple(members))

    def draw(self, frame_bgr_float, t, occluder_fn=None):
        for bird in sorted(self.members, key=lambda member: member.path[t, 2], reverse=True):
            bird.draw(frame_bgr_float, t, occluder_fn)


_PLANE = (np.array([
    (.50, -.012), (.365, -.077), (.101, -.088), (-.115, -.31), (-.232, -.321),
    (-.134, -.077), (-.358, -.067), (-.467, -.22), (-.50, -.202), (-.453, .045),
    (-.144, .073), (-.222, .235), (-.134, .229), (.091, .069), (.411, .048),
]),)
_HELICOPTER = (
    np.array([(.40, -.057), (.48, .036), (.39, .123), (.13, .16), (-.09, .10),
              (-.50, -.042), (-.49, -.188), (-.36, -.118), (-.076, -.067), (.18, -.11)]),
    np.array([(-.42, -.20), (.50, -.20), (.49, -.158), (.21, -.149), (.18, -.058),
              (.10, -.06), (.094, -.152), (-.42, -.166)]),
)


@dataclass
class Aircraft(_Track):
    """A distant plane or helicopter, optionally with a dusk strobe."""

    helicopter: bool
    direction: int
    strobe_phase: float | None

    @classmethod
    def spawn(cls, rng, scene_or_none, n_frames, fps):
        camera, size, seconds = _setup(scene_or_none, n_frames, fps)
        helicopter = rng.random() < .35
        width = rng.uniform(9, 16) if helicopter else rng.uniform(13, 38)
        depth = camera.f_px * width / rng.uniform(2.3, 7.6)
        side = rng.choice((-1, 1))
        speed = rng.uniform(20, 48) if helicopter else rng.uniform(40, 90)
        center = _anchor(rng, camera, size, depth)
        path = _drift(rng, center, seconds, [side * speed, rng.uniform(-1, 1), 0],
                      [0, 2, .025 * depth], [.03, .15, .09])
        dusk = scene_or_none is not None and scene_or_none.get("dusk", False)
        phase = rng.random() if dusk and rng.random() < .7 else None
        return cls(camera, path, fps, width, helicopter, side, phase)

    def draw(self, frame_bgr_float, t, occluder_fn=None):
        xy, width, z = self._project(t)
        shape = _HELICOPTER if self.helicopter else _PLANE
        polygons = [p * (self.direction, 1) for p in shape]
        _silhouette(frame_bgr_float, xy, width, polygons, (83, 68, 59), z, occluder_fn, .83)
        if self.strobe_phase is not None and (t / self.fps + self.strobe_phase) % 1.1 < .11:
            _spot(frame_bgr_float, xy + (width * .45 * self.direction, 0), 1.4, 1, 0,
                  (210, 239, 255), .92, z, occluder_fn)


@dataclass
class Insect(_Track):
    """An erratic, out-of-focus insect passing close to the lens."""

    @classmethod
    def spawn(cls, rng, scene_or_none, n_frames, fps):
        camera, size, seconds = _setup(scene_or_none, n_frames, fps)
        width = rng.uniform(.003, .012)
        depth = camera.f_px * width / rng.uniform(4.5, 12.5)
        center = _anchor(rng, camera, size, depth)
        path = _drift(rng, center, seconds, [0, 0, 0], depth * np.array([.23, .13, .07]),
                      rng.uniform(.9, 2.7, 3))
        path += _drift(rng, np.zeros(3), seconds, [0, 0, 0], depth * np.array([.10, .07, .05]),
                       rng.uniform(2.6, 4.7, 3))
        return cls(camera, path, fps, width)

    def draw(self, frame_bgr_float, t, occluder_fn=None):
        xy, width, z = self._project(t)
        before = max(0, t - 1)
        after = min(len(self.path) - 1, t + 1)
        u, v, _ = self.camera.project(self.path[[before, after]])
        angle = np.arctan2(v[1] - v[0], u[1] - u[0])
        _spot(frame_bgr_float, xy, width, .67, angle, (46, 39, 33), .67, z, occluder_fn)


_DEBRIS = {
    "leaf": np.array([(-.50, .01), (-.34, -.115), (-.12, -.22), (.17, -.23),
                      (.50, -.10), (.27, .035), (.04, .18), (-.26, .17), (-.39, .067)]),
    "seed": np.array([(-.50, -.17), (-.29, -.19), (.07, -.13), (.36, -.025), (.50, .093),
                      (.37, .182), (.24, .131), (.12, .054), (-.21, .011), (-.43, -.073)]),
    "debris": np.array([(-.50, -.13), (-.19, -.20), (.13, -.105), (.35, -.18), (.50, -.05),
                        (.36, .20), (.05, .136), (-.18, .22), (-.41, .095)]),
}


@dataclass
class Debris(_Track):
    """A tumbling leaf, seed or scrap moving with a gust of wind."""

    kind: str
    phase: float
    tumble_hz: float

    @classmethod
    def spawn(cls, rng, scene_or_none, n_frames, fps):
        camera, size, seconds = _setup(scene_or_none, n_frames, fps)
        kind = rng.choice(tuple(_DEBRIS))
        width = rng.uniform(.025, .13)
        depth = camera.f_px * width / rng.uniform(4, 16)
        center = _anchor(rng, camera, size, depth)
        velocity = depth * np.array([rng.uniform(-.10, .10), -rng.uniform(.012, .048), 0])
        path = _drift(rng, center, seconds, velocity, depth * np.array([.035, .019, .06]), [.44, .73, .29])
        return cls(camera, path, fps, width, kind, rng.uniform(0, 2 * np.pi), rng.uniform(.7, 2.2))

    def draw(self, frame_bgr_float, t, occluder_fn=None):
        xy, width, z = self._project(t)
        turn = self.phase + 2 * np.pi * self.tumble_hz * t / self.fps
        face = np.cos(turn)
        color = (63, 97, 105) if face >= 0 else (85, 114, 128)
        polygon = _DEBRIS[self.kind] * (1, .12 + .88 * face)
        polygon = polygon @ _rotation(.66 * turn)
        _silhouette(frame_bgr_float, xy, width, [polygon], color, z, occluder_fn, .9)


_CIRCLE = np.linspace(0, 2 * np.pi, 24, endpoint=False)
_BALLOON = np.column_stack((.50 * np.cos(_CIRCLE), .61 * np.sin(_CIRCLE)))
_KITE = np.array([(0, -.52), (.50, -.02), (0, .69), (-.50, -.02)])


@dataclass
class BalloonKite(_Track):
    """A slow balloon or a kite with a fluttering tail."""

    kite: bool
    phase: float
    color: tuple[int, int, int]

    @classmethod
    def spawn(cls, rng, scene_or_none, n_frames, fps):
        camera, size, seconds = _setup(scene_or_none, n_frames, fps)
        kite = rng.random() < .5
        width = rng.uniform(.55, 1.25) if kite else rng.uniform(.22, .50)
        depth = camera.f_px * width / rng.uniform(6, 20)
        center = _anchor(rng, camera, size, depth)
        velocity = depth * np.array([rng.uniform(-.06, .06), 0 if kite else .016, 0])
        path = _drift(rng, center, seconds, velocity, depth * np.array([.023, .022, .04]), [.28, .39, .22])
        colors = ((49, 62, 187), (164, 100, 62), (50, 143, 191))
        return cls(camera, path, fps, width, kite, rng.uniform(0, 2 * np.pi), colors[rng.integers(3)])

    def draw(self, frame_bgr_float, t, occluder_fn=None):
        xy, width, z = self._project(t)
        phase = self.phase + 2.9 * t / self.fps
        body = _KITE if self.kite else _BALLOON
        start = .68 if self.kite else .58
        y = np.linspace(start, 2.2, 14)
        center = .21 * (y - start) * np.sin(phase - 4.2 * (y - start))
        half_width = .027 if self.kite else .013
        tail = np.column_stack((np.r_[center - half_width, (center + half_width)[::-1]],
                                np.r_[y, y[::-1]]))
        rotation = _rotation((.41 if self.kite else .19) * np.sin(phase))
        polygons = [body @ rotation, tail @ rotation]
        _silhouette(frame_bgr_float, xy, width, polygons, self.color, z, occluder_fn, .88)


def spawn_distractor(rng, scene_or_none, n_frames, fps):
    """Sample one negative, with balloons and kites in 3% of draws."""
    kind = rng.choice((Bird, Aircraft, Insect, Debris, BalloonKite), p=(.48, .14, .19, .16, .03))
    return kind.spawn(rng, scene_or_none, n_frames, fps)


def _sky(size, dusk=False):
    w, h = size
    top, bottom = ((104, 75, 70), (181, 174, 220)) if dusk else ((214, 152, 107), (247, 230, 207))
    mix = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to((1 - mix) * np.float32(top) + mix * np.float32(bottom), (h, w, 3))


def _text(frame, message, xy, scale=.52, color=(225, 232, 240)):
    cv2.putText(frame, message, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _bird_tiles(prototype, size):
    w, h = size
    camera = _camera(size, h / 2)
    for species in _WINGS:
        tiles = []
        poses = [(10, 0, .89, .22), (20, 0, .89, .44),
                 (40, np.pi / 2, .25, .68), (40, 3 * np.pi / 2, .25, .68)]
        for span, phase, glide_offset, heading in poses:
            depth = camera.f_px * prototype.width_m / span
            position = camera.unproject(w / 2, h / 2, depth)[None, :]
            bird = replace(prototype, camera=camera, path=position, species=species, phase=phase,
                           glide_offset=glide_offset, heading=heading, color=_BIRD_STYLE[species][3])
            tile = _sky(size).copy()
            bird.draw(tile, 0, None)
            tiles.append(tile.astype(np.uint8))
        yield species.capitalize(), tiles


def _contact_sheet(rows):
    tile_h, tile_w = rows[0][1][0].shape[:2]
    gap, left, top = 12, 156, 94
    pitch = tile_h + gap
    divider = 24
    sheet = np.full((top + len(rows) * pitch + divider, left + 4 * (tile_w + gap), 3),
                    (34, 28, 25), np.uint8)
    _text(sheet, "Procedural hard negatives", (16, 30), .79)
    _text(sheet, "Bird wingspans and video crops at native pixel scale", (16, 55), .50, (180, 182, 184))
    for i, heading in enumerate(("10 px / spread", "20 px / spread", "40 px / upstroke", "40 px / downstroke")):
        _text(sheet, heading, (left + i * (tile_w + gap), 82), .39)
    for j, (label, tiles) in enumerate(rows):
        y = top + j * pitch
        if j == len(_WINGS):
            for i, timestamp in enumerate(("0.6 s", "1.8 s", "3.0 s", "4.2 s")):
                _text(sheet, timestamp, (left + i * (tile_w + gap), y + divider - 9), .39)
        if j >= len(_WINGS):
            y += divider
        _text(sheet, label, (16, y + tile_h // 2 + 6))
        for i, tile in enumerate(tiles):
            x = left + i * (tile_w + gap)
            sheet[y:y + tile_h, x:x + tile_w] = tile
    return sheet


def _demo(path):
    size, tile_size, fps = (960, 540), (142, 72), 30
    count = 5 * fps
    camera = _camera(size, 395)
    scene = dict(camera=asdict(camera), size=size)
    rng = np.random.default_rng(22)
    birds = Bird.spawn(rng, scene, count, fps)
    aircraft = Aircraft.spawn(rng, dict(scene, dusk=True), count, fps)
    insect = Insect.spawn(rng, scene, count, fps)
    debris = Debris.spawn(rng, scene, count, fps)
    balloon_kite = BalloonKite.spawn(rng, scene, count, fps)
    subjects = [
        (birds, "Bird flock" if len(birds.members) > 1 else birds.members[0].species.capitalize()),
        (aircraft, "Helicopter" if aircraft.helicopter else "Plane"),
        (insect, "Insect"), (debris, debris.kind.capitalize()),
        (balloon_kite, "Kite" if balloon_kite.kite else "Balloon"),
    ]
    rows = list(_bird_tiles(birds.members[0], tile_size))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError(f"Cannot write video to {path}")
    try:
        for subject, label in subjects:
            bg = _sky(size, dusk=subject is aircraft)
            tiles = []
            for t in range(count):
                frame = bg.copy()
                subject.draw(frame, t)
                rendered = np.rint(frame).astype(np.uint8)
                if subject is not birds and t in (18, 54, 90, 126):
                    u, v, _ = camera.project(subject.path[t])
                    tw, th = tile_size
                    x = int(np.clip(round(u) - tw // 2, 0, size[0] - tw))
                    y = int(np.clip(round(v) - th // 2, 0, size[1] - th))
                    tiles.append(rendered[y:y + th, x:x + tw].copy())
                _text(rendered, label, (22, size[1] - 23), .68, (55, 47, 43))
                writer.write(rendered)
            if tiles:
                rows.append((label, tiles))
    finally:
        writer.release()
    jpg = path.with_suffix(".jpg")
    ok, encoded = cv2.imencode(".jpg", _contact_sheet(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise OSError(f"Cannot encode contact sheet {jpg}")
    jpg.write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", required=True, type=Path, metavar="OUT.mp4",
                        help="render five seconds per kind and an adjacent JPG contact sheet")
    args = parser.parse_args()
    if args.demo.suffix.lower() != ".mp4":
        parser.error("--demo requires an .mp4 output path")
    _demo(args.demo)


if __name__ == "__main__":
    main()
