"""Turn a synth3d shot YAML into plan.json for the Unreal renderer (no bpy, no Unreal).

Unreal only renders. All planning (camera, drone paths, distractors, environment) is
reused from synth3d.

Conventions of plan.json: world coordinates are synth3d/Blender metres, Z up, right-handed.
camera.yaw_deg = heading of the VIEW direction, counter-clockwise from +X in the XY plane;
camera.pitch_deg = up-positive tilt of the view direction; roll_deg = rotation about the view
axis (0 = horizon level). Drone/distractor track yaw_deg = heading CCW from +X.
env.sun_azimuth_deg = direction FROM the ground point TO the sun, CCW from +X (this is already
the synth3d convention, see world/environment.py); sun_elev_deg = elevation above the horizon.
synth3d's internal camera is a Blender Euler / right-up-forward basis; yaw/pitch/roll here are
derived from its forward vector and checked by a round-trip test (view point -> image centre).

    python -m synthue.plan synth3d/shots/crossing.yaml --out build/crossing
"""

import argparse
from dataclasses import replace
import json
from math import asin, atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from pathlib import Path
from random import Random

from synth3d.shot import plan_shot
from synth3d.shot_schema import frame_size, read_shot
from synth3d.shotpath import Camera

try:  # presets are plain tuples; fall back if the module layout changes
    from synth3d.environment import PRESETS
except ImportError:  # pragma: no cover
    PRESETS = {"noon": ("noon_grass", .65, 55, 4, (1, .96, .9), .6)}

VERSION = 1
EYE = 1.6
# Cameras of the synth3d village base scene (build_base_scene.py: position z 1.6, aim, hfov 60).
VILLAGE_CAMERAS = {"cam_street": ((0, 0, EYE), (0, 20, 4.4)), "cam_garden": ((8, 3, EYE), (3, 21, 4.2))}
TREE_KINDS = ("spruce", "beech", "birch")
N_TREES, N_HUTS = 70, 3


def _unit(v):
    n = sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera_spec(spot):
    """Camera metadata (position + orientation) for a synth3d camera spot name."""
    if spot in VILLAGE_CAMERAS:
        pos, aim = VILLAGE_CAMERAS[spot]
        forward = _unit(tuple(a - p for a, p in zip(aim, pos)))
        right = _unit(_cross(forward, (0, 0, 1)))
        up = _cross(right, forward)
        return {"position": list(pos), "right": list(right), "up": list(up),
                "forward": list(forward), "hfov_deg": 60}
    try:
        from synth3d.world import forest_layout
    except ImportError:  # pragma: no cover
        forest_layout = None
    for cam in getattr(forest_layout, "CAMERAS", ()):
        if cam["name"] == spot:
            # The UE ground is flat at z = 0, so the forest relief height is replaced by eye height.
            return {"position": [cam["x"], cam["y"], EYE], "yaw_deg": cam["yaw"],
                    "pitch_deg": cam["pitch"], "roll_deg": 0, "hfov_deg": forest_layout.HFOV_DEG}
    raise ValueError(f"Unknown camera spot {spot!r}")


def _angles(camera):
    f = camera.forward
    return degrees(atan2(f[1], f[0])), degrees(asin(max(-1, min(1, f[2]))))


def pose_axes(yaw_deg, pitch_deg, roll_deg=0.0):
    """(right, up, forward) unit vectors for a plan.json camera pose (see module docstring)."""
    y, p, r = radians(yaw_deg), radians(pitch_deg), radians(roll_deg)
    forward = (cos(p) * cos(y), cos(p) * sin(y), sin(p))
    right0 = (sin(y), -cos(y), 0.0)
    up0 = _cross(right0, forward)
    right = tuple(a * cos(r) + b * sin(r) for a, b in zip(right0, up0))
    up = tuple(b * cos(r) - a * sin(r) for a, b in zip(right0, up0))
    return right, up, forward


def pose_camera(pos, yaw_deg, pitch_deg, roll_deg, hfov_deg, aspect):
    """synth3d Camera for a plan.json pose (used by post.py for projection)."""
    right, up, forward = pose_axes(yaw_deg, pitch_deg, roll_deg)
    return Camera(tuple(pos), right, up, forward, hfov_deg, aspect)


def _roll(camera):
    """Roll about the view axis: angle of the camera right vector against the level right vector."""
    f = camera.forward
    right0 = _unit((f[1], -f[0], 0))
    up0 = _cross(right0, f)
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    return degrees(atan2(dot(camera.right, up0), dot(camera.right, right0)))


def generate_world(seed, camera):
    """Seeded UE world: trees in a 15-150 m ring in front of the camera, plus a few huts.

    Returns (objects dict in the synth3d manifest format, trees list, huts list).
    """
    rng = Random(f"{seed}:ue-world")
    yaw, _ = _angles(camera)
    cx, cy = camera.position[:2]
    trees, huts, objects = [], [], {}

    def place(r_min, r_max, spread):
        radius = sqrt(rng.uniform(r_min ** 2, r_max ** 2))
        angle = yaw + rng.uniform(-spread, spread)
        return (cx + radius * cos(radians(angle)), cy + radius * sin(radians(angle)))

    for i in range(1, N_TREES + 1):
        x, y = place(15, 150, 50)
        height = rng.uniform(8, 22)
        kind = rng.choice(TREE_KINDS)
        trees.append({"x": round(x, 3), "y": round(y, 3), "height_m": round(height, 2), "kind": kind})
        objects[f"tree_{i}"] = {"position": (x, y, height / 2), "size": (height * .4, height * .4, height)}
    for i in range(1, N_HUTS + 1):
        x, y = place(25, 70, 35)
        huts.append({"kind": "hut", "x": round(x, 3), "y": round(y, 3), "height_m": 5.0})
        objects[f"house_{i}"] = {"position": (x, y, 2.5), "size": (8, 6, 5), "aim": (x, y, 2)}
    return objects, trees, huts


def _yaws(points):
    """Heading in degrees along the XY track; holds the last heading when standing still."""
    result, last = [], 0.0
    for i, p in enumerate(points):
        q = points[i + 1] if i + 1 < len(points) else None
        d = (q[0] - p[0], q[1] - p[1]) if q else (points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]) if i else (0, 0)
        if hypot(*d) > 1e-6:
            last = degrees(atan2(d[1], d[0]))
        result.append(round(last, 3))
    return result


def _track(positions, count):
    pts = [tuple(p) for p in positions[1:count + 1]]  # plan_shot samples frames -1..count
    return [[round(c, 4) for c in p] + [yaw] for p, yaw in zip(pts, _yaws(pts))]


def _camera_track(clip, base_yaw, base_pitch, roll):
    """Per-frame camera pose when pan/tilt/shake is active (same formula as synth3d shot_render)."""
    settings, shake = clip["camera_settings"], clip["hazards"]["shake"]
    if not (settings["pan"] or settings["tilt"] or shake):
        return None
    rng = Random(f"{clip['seed']}:camera")
    yaw_phase, pitch_phase = (rng.uniform(0, 2 * pi) for _ in range(2))
    pos, step, seconds = clip["projection"]["position"], clip["sample_step_s"], clip["seconds"]
    track = []
    for i in range(clip["n_frames"]):
        t = min(seconds, max(0, i * step))
        phase = t / seconds
        yaw = base_yaw + settings["pan"] * phase + shake * sin(31 * t + yaw_phase)
        pitch = base_pitch + settings["tilt"] * phase + shake * sin(43 * t + pitch_phase)
        track.append([round(v, 4) for v in (*pos, yaw, pitch, roll)])
    return track


def _environment(clip):
    env, hazards = clip["env"], clip["hazards"]
    preset = env.get("preset") or env.get("time_of_day") or "noon"
    hdri, _, elev, strength, colour, _ = PRESETS.get(preset, PRESETS["noon"])
    fog = env.get("fog_density", env.get("fog", env.get("haze", 0) * .05))
    snow = float(env.get("snow", env.get("snow_intensity", 1 if preset == "snow" else 0)))
    return {"preset": preset,
            "sun_elev_deg": env.get("sun_elevation_deg", env.get("sun_elev", elev)),
            "sun_azimuth_deg": env.get("sun_azimuth_deg", 225),
            "sun_strength": env.get("sun_strength", strength),
            "sun_color": list(env.get("sun_color", colour)),
            "fog_density": fog,
            "clouds": env.get("clouds", 1 if preset == "overcast" else 0),
            "rain": max(clip["rain"]["intensity"], env.get("rain", env.get("rain_intensity", 0))),
            "snow": snow,
            "hdri": env.get("hdri_name", hdri),
            "exposure_ev": env.get("exposure", 0) + hazards["exposure"]}


def build_plan(shot_yaml_path, frames=None, res=None):
    """Return (plan dict, clip) for a shot file. `res` is (w, h) or "WxH"."""
    path = Path(shot_yaml_path)
    shot = read_shot(path)
    size = frame_size(res) if res is not None else None
    spec = camera_spec(shot["camera"]["spot"])
    width, height = size or shot["camera"]["resolution"] or (1920, 1080)
    camera = Camera.from_metadata(spec, width / height)
    objects, trees, huts = generate_world(shot["seed"], camera)
    metadata = {"cameras": {shot["camera"]["spot"]: spec}, "objects": objects}
    clip = plan_shot(shot, path.stem, metadata, size, frames=frames)
    count = clip["n_frames"]
    proj = clip["projection"]
    cam = Camera(tuple(proj["position"]), tuple(proj["right"]), tuple(proj["up"]), tuple(proj["forward"]),
                 proj["hfov_deg"], proj["aspect"])
    yaw, pitch = _angles(cam)
    roll = _roll(cam)
    env = _environment(clip)
    hazards = clip["hazards"]
    obstacles = [{"kind": o["kind"], "x": o["x"], "y": o["y"], "height_m": o["height"]}
                 for o in clip["obstacles"]["extra"]] + huts
    drones = [{"id": d["id"], "model": d["model"],
               "colour": [round(c, 4) for c in (d["colour"] or (.45, .45, .45))],
               "wingspan_m": round(d["wingspan_m"], 4), "track": _track(d["positions"], count)}
              for d in clip["drones"]]
    distractors = []
    for i, d in enumerate(clip["distractor_tracks"]):
        distractors.append({"id": 101 + i, "kind": d["kind"], "size_m": d["size"],
                            "track": _track(d["positions"], count)})
    plan = {
        "version": VERSION, "fps": clip["fps"], "frames": count,
        "resolution": [clip["width"], clip["height"]], "seed": clip["seed"],
        "camera": {"pos": [round(v, 4) for v in proj["position"]], "yaw_deg": round(yaw, 4),
                   "pitch_deg": round(pitch, 4), "roll_deg": round(roll, 4),
                   "hfov_deg": proj["hfov_deg"], "track": _camera_track(clip, yaw, pitch, roll)},
        "env": env,
        "world": {"ground": "snow" if env["snow"] > 0 else "grass", "trees": trees, "obstacles": obstacles},
        "drones": drones, "distractors": distractors,
        "post": {"rolling_shutter": clip["camera_settings"]["rolling_shutter"],
                 "readout_ms": clip["camera_settings"]["readout_ms"], "noise": hazards["noise"],
                 "lens_dirt": hazards["lens_dirt"], "lens_drops": hazards["lens_rain_drops"],
                 "motion_blur": hazards["motion_blur"], "shake": hazards["shake"]},
        "conditions": {
            "name": clip["name"], "renderer": "unreal", "scene": "ue_forest", "shot_scene": clip["scene"],
            "scenario": clip["scenario"], "seconds": clip["seconds"], "fps": clip["fps"],
            "width": clip["width"], "height": clip["height"], "n_frames": count,
            "sample_step_s": clip["sample_step_s"], "seed": clip["seed"], "look": clip["look"],
            "camera": clip["camera"], "camera_settings": clip["camera_settings"], "env": clip["env"],
            "hazards": hazards, "rain": clip["rain"], "n_drones": len(drones),
            "drone_models": {str(d["id"]): d["model"] for d in drones},
            "distractor_tracks": [{"id": 101 + i, "kind": d["kind"], "size": d["size"]}
                                  for i, d in enumerate(clip["distractor_tracks"])],
            "obstacles": clip["obstacles"], "occluder_toggles": clip["occluder_toggles"]},
    }
    return plan, clip


def make_plan(shot_yaml_path, out_dir, frames=None, res=None):
    """Write out_dir/plan.json and return the plan dict."""
    plan, _ = build_plan(shot_yaml_path, frames=frames, res=res)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, help="Sample this many frames evenly over the shot")
    parser.add_argument("--res", help="WxH, e.g. 1280x720")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    try:
        plan = make_plan(args.shot, args.out, frames=args.frames, res=args.res)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{args.out / 'plan.json'}: {plan['frames']} frames, {len(plan['drones'])} drones, "
          f"{len(plan['distractors'])} distractors, {len(plan['world']['trees'])} trees")


if __name__ == "__main__":
    main()
