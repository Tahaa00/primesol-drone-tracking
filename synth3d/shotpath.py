"""Project screen directions, resolve shot waypoints, and sample smooth paths."""

from dataclasses import dataclass
from math import cos, dist, isfinite, radians, sin, tan


SCREEN_X = {"left_edge": .02, "left": .25, "center": .5, "right": .75, "right_edge": .98}
MOVES = ("pos", "behind", "through_tree", "exit", "enter", "cross_in_front_of", "cross_behind")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def number(value, label, minimum=None):
    if (type(value) not in (int, float) or not isfinite(value)
            or minimum is not None and value < minimum):
        raise ValueError(f"{label} must be finite" + (f" and at least {minimum}" if minimum is not None else ""))
    return float(value)


@dataclass(frozen=True)
class Camera:
    position: tuple
    right: tuple
    up: tuple
    forward: tuple
    hfov_deg: float
    aspect: float

    @classmethod
    def from_metadata(cls, spec, aspect):
        if "forward" in spec:
            return cls(spec["position"], spec["right"], spec["up"], spec["forward"], spec["hfov_deg"], aspect)
        # Blender XYZ Euler convention used by the world builder.
        yaw = radians(spec["yaw_deg"] - 90)
        pitch = radians(90 + spec["pitch_deg"])
        roll = radians(spec.get("roll_deg", 0))
        cy, sy, cp, sp, cr, sr = cos(yaw), sin(yaw), cos(pitch), sin(pitch), cos(roll), sin(roll)
        right = (cy * cr, sy * cr, -sr)
        up = (cy * sr * sp - sy * cp, sy * sr * sp + cy * cp, cr * sp)
        forward = (-cy * sr * cp - sy * sp, cy * sp - sy * sr * cp, -cr * cp)
        return cls(spec["position"], right, up, forward, spec["hfov_deg"], aspect)

    def project(self, point):
        offset = tuple(p - o for p, o in zip(point, self.position))
        depth = dot(offset, self.forward)
        if depth <= 0:
            raise ValueError(f"Point {point} is behind the camera")
        scale = 2 * depth * tan(radians(self.hfov_deg / 2))
        return (.5 + dot(offset, self.right) / scale,
                .5 - dot(offset, self.up) * self.aspect / scale, depth)

    def point(self, x, y, depth, altitude=None):
        scale = 2 * depth * tan(radians(self.hfov_deg / 2))
        h = (x - .5) * scale
        v = (.5 - y) * scale / self.aspect
        if altitude is not None:
            v = (altitude - self.position[2] - h * self.right[2] - depth * self.forward[2]) / self.up[2]
        return tuple(o + h * r + v * u + depth * f for o, r, u, f in
                     zip(self.position, self.right, self.up, self.forward))


@dataclass(frozen=True)
class Waypoint:
    time: float
    point: tuple
    speed: float | None = None


def _tangent(knots, i):
    here = knots[i]
    slopes = []
    for j in (i - 1, i + 1):
        if 0 <= j < len(knots):
            other = knots[j]
            slopes.append(tuple((b - a) / (other.time - here.time) for a, b in zip(here.point, other.point)))
    if len(slopes) == 2:
        # Harmonic mean at interior knots, so a hold or reversal has no overshoot.
        direction = tuple(2 * a * b / (a + b) if a * b > 0 else 0 for a, b in zip(*slopes))
    else:
        direction = slopes[0] if slopes else (0, 0, 0)
    speed = dist((0, 0, 0), direction)
    if here.speed is not None and speed > 0:
        return tuple(v * min(1, here.speed / speed) for v in direction)
    return direction


def sample_path(knots, time):
    """Sample a time-aware cubic Hermite spline with monotone axis tangents."""
    if time <= knots[0].time:
        return knots[0].point
    if time >= knots[-1].time:
        return knots[-1].point
    for i, (left, right) in enumerate(zip(knots, knots[1:])):
        if time <= right.time:
            dt = right.time - left.time
            t = (time - left.time) / dt
            a = (1 + 2 * t) * (1 - t) ** 2
            b = t * (1 - t) ** 2 * dt
            c = t**2 * (3 - 2 * t)
            d = t**2 * (t - 1) * dt
            return tuple(a*p + b*u + c*q + d*v for p, u, q, v in
                         zip(left.point, _tangent(knots, i), right.point, _tangent(knots, i + 1)))


def _screen(value, default_y):
    if isinstance(value, str) and value in SCREEN_X:
        return SCREEN_X[value], default_y
    if isinstance(value, (list, tuple)) and len(value) == 2:
        x, y = value
    elif isinstance(value, dict) and value.keys() == {"x", "y"}:
        x, y = value["x"], value["y"]
    else:
        raise ValueError(f"Invalid screen position {value!r}")
    x, y = number(x, "screen x", 0), number(y, "screen y", 0)
    if max(x, y) > 1:
        raise ValueError("Screen fractions must be at most 1")
    return x, y


def _point(spec, time, previous, camera, objects, get_path):
    moves = [move for move in MOVES if move in spec]
    if len(moves) != 1:
        raise ValueError(f"A waypoint needs exactly one of {', '.join(MOVES)}")
    move = moves[0]
    target = spec[move]
    x, y, depth = camera.project(previous.point) if previous else (.5, .35, 20)
    requested = number(spec["dist_m"], "dist_m", .1) if "dist_m" in spec else None
    altitude = number(spec["alt_m"], "alt_m") if "alt_m" in spec else None
    if move == "pos":
        x, y = _screen(target, y)
    elif move in ("exit", "enter"):
        edges = {"left": (-.08, .08), "right": (1.08, .92), "top": (-.14, .14)}
        if not isinstance(target, str) or target not in edges:
            raise ValueError(f"{move} needs left, right, or top")
        edge = edges[target][move == "enter"]
        x, y = (x, edge) if target == "top" else (edge, y)
        if move == "enter":
            x, y = (max(.08, min(.92, value)) for value in (x, y))
        if target == "top" and altitude is not None:
            raise ValueError(f"{move}:top sets altitude through the screen edge")
    elif move in ("behind", "through_tree"):
        if not isinstance(target, str):
            raise ValueError(f"Unknown occluder {target!r}")
        suffix = "crown" if move == "through_tree" else "trunk"
        obj = objects.get(target) or objects.get(f"{target}_{suffix}")
        if obj is None:
            raise ValueError(f"Unknown occluder {target!r}")
        x, y, center_depth = camera.project(obj.get("aim", obj["position"]))
        back = camera.project(obj["position"])[2]
        back += sum(abs(axis) * size / 2 for axis, size in zip(camera.forward, obj["size"]))
        depth = max(center_depth + 1, back + 1)
        if requested is not None and requested < depth:
            raise ValueError(f"dist_m must be at least {depth:.2f} to go behind {target}")
        if altitude is not None:
            raise ValueError(f"{move} uses the occluder's screen altitude")
    else:
        if time is None or type(target) is not int:
            raise ValueError(f"{move} needs an explicit time and integer drone id")
        other = sample_path(get_path(target), time)
        x, y, other_depth = camera.project(other)
        front = move == "cross_in_front_of"
        depth = other_depth * (.65 if front else 1.45)
        if requested is not None and (requested >= other_depth if front else requested <= other_depth):
            raise ValueError(f"dist_m puts this drone on the wrong side of drone {target}")
        if altitude is not None:
            raise ValueError(f"{move} uses the other drone's screen altitude")
    return camera.point(x, y, depth if requested is None else requested, altitude)


def resolve_paths(drones, camera, objects, seconds):
    """Return {drone_id: waypoints}, resolving cross moves at the other drone's pose."""
    paths = {}
    for drone in drones:
        if not isinstance(drone, dict):
            raise ValueError("Each drone must be a mapping")
        track_id = drone.get("id")
        if type(track_id) is not int or track_id < 1 or track_id in paths:
            raise ValueError("Drone IDs must be unique positive integers")
        paths[track_id] = drone
    if not paths:
        raise ValueError("A shot needs at least one drone")

    resolved, pending = {}, set()

    def get_path(track_id):
        if track_id in resolved:
            return resolved[track_id]
        if track_id in pending:
            raise ValueError(f"Cyclic cross reference to drone {track_id}")
        if track_id not in paths:
            raise ValueError(f"Unknown drone id {track_id}")
        drone = paths[track_id]
        path = drone.get("path")
        start = drone.get("start_time", 0)
        default_speed = drone.get("speed")
        if not isinstance(path, list) or not path:
            raise ValueError(f"Drone {track_id} needs a waypoint list")
        pending.add(track_id)
        knots = []
        for spec in path:
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid waypoint for drone {track_id}: {spec!r}")
            unknown = spec.keys() - {*MOVES, "at", "dist_m", "alt_m", "speed"}
            if unknown:
                raise ValueError(f"Unknown waypoint options: {', '.join(sorted(unknown))}")
            previous = knots[-1] if knots else None
            speed = number(spec["speed"], "speed", 0) if "speed" in spec else default_speed
            time = start + number(spec["at"], "at", 0) if "at" in spec else (None if previous else start)
            point = _point(spec, time, previous, camera, objects, get_path)
            if time is None:
                if not speed:
                    raise ValueError("A waypoint without at needs a positive speed")
                time = previous.time + dist(previous.point, point) / speed
            if time > seconds + 1e-7 or previous and time <= previous.time:
                raise ValueError(f"Drone {track_id} waypoint times must increase within 0..{seconds}s")
            knots.append(Waypoint(time, point, speed))
        if drone.get("named_path") and default_speed is not None and len(knots) > 1:
            length = sum(dist(a.point, b.point) for a, b in zip(knots, knots[1:]))
            scale = length / (default_speed * (knots[-1].time - start))
            knots = [Waypoint(start + (knot.time - start) * scale, knot.point, knot.speed)
                     for knot in knots]
        resolved[track_id] = knots
        pending.remove(track_id)
        return knots

    for track_id in paths:
        get_path(track_id)
    return resolved
