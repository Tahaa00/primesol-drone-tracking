"""Normalize directed shot YAML and validate factor overrides before launching Blender."""

from copy import deepcopy
from pathlib import Path
import re

from synth3d.preset import DISTRACTORS, MODELS
from synth3d.shotpath import number


WINGSPANS = {"x500": .64, "cf2": .11, "mavic": .38, "fpv": .29, "hex": 1.18}
MOVES = ("crossing", "behind_hut", "through_crown", "exit_reenter", "hover", "orbit")
BIRD_SIZES = {"sparrow": .22, "pigeon": .55, "gull": 1.05}
CAMERA = {"spot": "cam_street", "fov": None, "height": None, "pan": 0, "tilt": 0,
          "resolution": None, "fps": 24, "duration": 4, "lens_dirt": None,
          "lens_drops": None, "rolling_shutter": None, "readout_ms": 20}
LENS_ALIASES = {"lens_dirt": "lens_dirt", "lens_drops": "lens_rain_drops",
                "rolling_shutter": "rolling_shutter"}
DRONE_ALIASES = {"airframe": "model", "size": "wingspan_m", "color": "colour",
                 "color_variation": "colour_variation"}
DRONE = {"id": None, "model": None, "colour": None, "colour_variation": 0,
         "wingspan_m": None, "size_variation": 0, "speed": None, "path": "crossing",
         "start_time": 0}
BIRDS = {"count": 0, "species": "pigeon", "size": None, "flock": False, "path": "random"}
FLYING = {"kind": "leaf", "count": 1, "size": None, "path": "random"}
OBSTACLE = {"id": None, "kind": "pole", "x": 0, "y": 15, "height": None}
ENV = dict.fromkeys(("preset", "sky", "hdri_name", "hdri_strength", "hdri_rotation_deg",
                     "sun_elev", "sun_elevation_deg", "sun_azimuth_deg", "sun_strength",
                     "sun_color", "sun_angle_deg", "sun_from_hdri", "time_of_day", "clouds",
                     "fog", "fog_density", "haze", "rain", "rain_intensity",
                     "wind", "tree_sway", "wind_sway_deg", "wind_freq_hz", "exposure"))
HAZARDS = {"shake": 0, "motion_blur": True, "shutter": .45, "lens_dirt": 0,
           "lens_rain_drops": 0, "exposure": 0, "noise": 0, "rolling_shutter": False}


def _mapping(value, defaults, label, aliases=None):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    result = deepcopy(defaults)
    seen = set()
    for name, item in value.items():
        key = aliases.get(name, name) if aliases and isinstance(name, str) else name
        if key not in defaults or key in seen:
            raise ValueError(f"Unknown or duplicate {label} field {name!r}")
        seen.add(key)
        result[key] = item
    return result


def _bounds(value, label, low=None, high=None):
    value = number(value, label, low)
    if high is not None and value > high:
        raise ValueError(f"{label} must be at most {high}")
    return value


def _optional(value, label, low=None, high=None):
    return None if value is None else _bounds(value, label, low, high)


def _integer(value, label, low=None, high=None):
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{label} is outside its allowed range")
    return value


def _choice(value, options, label):
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"{label} must be one of {', '.join(options)}")
    return value


def _bool(value, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be true or false")
    return value


def _name(value, label):
    if not isinstance(value, str) or not value or not re.fullmatch(r"[\w.-]+", value) or value in (".", ".."):
        raise ValueError(f"{label} must be a name using letters, numbers, dots, dashes or underscores")
    return value


def _list(value, label):
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _rgb(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain three RGB channels")
    return [_bounds(channel, label, 0, 1) for channel in value]


def frame_size(value):
    match = re.fullmatch(r"(\d+)[xX](\d+)", value) if isinstance(value, str) else None
    if match:
        value = tuple(map(int, match.groups()))
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(dim) is not int or not 4 <= dim <= 16384 or dim % 2 for dim in value)):
        raise ValueError("resolution needs even width and height in 4..16384, e.g. 640x360")
    return tuple(value)


def _drone_items(value):
    if type(value) is int:
        return [{} for _ in range(_integer(value, "drones", 1))]
    return _list(value, "drones")


def _expand(key, value):
    if key == "drones":
        return _drone_items(value)
    if key == "camera" and isinstance(value, str):
        return {"spot": value}
    if key == "distractors" and isinstance(value, list):
        return {"legacy": value}
    if key == "rain" and type(value) in (int, float):
        return {"intensity": value}
    return value


def _override(shot, item, yaml):
    key, sep, raw = item.partition("=")
    key = {"fps": "camera.fps", "seconds": "camera.duration"}.get(key, key)
    parts = key.split(".")
    if len(parts) == 3 and parts[0] == "drones":
        parts[-1] = DRONE_ALIASES.get(parts[-1], parts[-1])
    if not sep or any(not re.fullmatch(r"[A-Za-z_][\w-]*|\d+", part) for part in parts):
        raise ValueError(f"Expected --set a.b=c, got {item!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML value for {key}") from exc
    target = shot
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(target, list) and part.isdecimal() and int(part) < len(target):
            index = int(part)
            if last:
                target[index] = value
            else:
                target = target[index]
        elif isinstance(target, dict):
            if last:
                if len(parts) == 3 and parts[0] == "drones":
                    for alias, field in DRONE_ALIASES.items():
                        if part == field:
                            target.pop(alias, None)
                if len(parts) == 2 and parts[0] == "env":
                    alias = {"sun_elev": "sun_elevation_deg", "sun_elevation_deg": "sun_elev"}.get(part)
                    if alias:
                        target.pop(alias, None)
                target[part] = value
            else:
                target[part] = _expand(part, target.get(part, 1 if part == "drones" else {}))
                target = target[part]
        else:
            raise ValueError(f"Cannot set {key}: invalid path at {part!r}")


def read_shot(path: Path, overrides=()):
    import yaml

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("Expected a YAML mapping")
        legacy = {"fps": "fps", "seconds": "duration"}
        for old, new in legacy.items():
            if old in raw:
                camera = _expand("camera", raw.get("camera", {}))
                if not isinstance(camera, dict):
                    raise ValueError("camera must be a mapping or manifest spot")
                value = raw.pop(old)
                if value is not None:
                    camera[new] = value
                raw["camera"] = camera
        for item in overrides:
            _override(raw, item, yaml)
        return normalize_shot(raw)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def normalize_shot(raw):
    shot = _mapping(raw, {"scene": "base_village", "camera": {}, "seconds": None, "fps": None,
                          "seed": 1, "engine": "EEVEE", "scenario": None, "drones": 1,
                          "look": "different", "distractors": {}, "env": {}, "rain": {},
                          "obstacles": {}, "hazards": {}}, "shot")
    shot["scene"] = _name(shot["scene"], "scene")
    _integer(shot["seed"], "seed")
    _choice(shot["engine"], ("EEVEE", "CYCLES"), "engine")
    _choice(shot["look"], ("same", "different"), "look")
    if shot["scenario"] is not None and (not isinstance(shot["scenario"], str) or not shot["scenario"]):
        raise ValueError("scenario must be a nonempty string")
    camera = _mapping(_expand("camera", shot["camera"]), CAMERA, "camera")
    shot["camera"] = camera
    _name(camera["spot"], "camera.spot")
    camera["fov"] = _optional(camera["fov"], "camera.fov", 1, 179)
    camera["height"] = _optional(camera["height"], "camera.height", 0)
    for key in ("pan", "tilt"):
        camera[key] = _bounds(camera[key], f"camera.{key}")
    if camera["resolution"] is not None:
        camera["resolution"] = frame_size(camera["resolution"])
    shot["fps"] = camera["fps"] = _integer(
        camera["fps"] if shot["fps"] is None else shot["fps"], "camera.fps", 1, 32767)
    shot["seconds"] = camera["duration"] = _bounds(
        camera["duration"] if shot["seconds"] is None else shot["seconds"], "camera.duration", .001)

    drones = [_mapping(item, DRONE, "drone", DRONE_ALIASES)
              for item in _drone_items(shot["drones"])]
    if not drones:
        raise ValueError("A shot needs at least one drone")
    ids = set()
    for index, drone in enumerate(drones, 1):
        track_id = drone["id"] if drone["id"] is not None else index
        if _integer(track_id, "drone.id", 1) in ids:
            raise ValueError("Drone IDs must be unique")
        drone["id"] = track_id
        ids.add(track_id)
        if drone["model"] is not None:
            _choice(drone["model"], MODELS, "drone.model")
        if drone["colour"] is not None:
            drone["colour"] = _rgb(drone["colour"], "drone.colour")
        for key in ("colour_variation", "size_variation"):
            drone[key] = _bounds(drone[key], f"drone.{key}", 0, 1)
        for key in ("wingspan_m", "speed"):
            drone[key] = _optional(drone[key], f"drone.{key}", .001)
        drone["start_time"] = _bounds(drone["start_time"], "drone.start_time", 0)
        if drone["start_time"] >= shot["seconds"]:
            raise ValueError("drone.start_time must be before the end of the shot")
        _path(drone["path"], MOVES, "drone.path")
    shot["drones"] = drones
    shot["distractors"] = _distractors(shot["distractors"])
    shot["env"] = _environment(shot["env"])

    rain = _mapping(_expand("rain", shot["rain"]), {"intensity": 0, "streak_length": 12}, "rain")
    rain["intensity"] = _bounds(rain["intensity"], "rain.intensity", 0, 1)
    rain["streak_length"] = _bounds(rain["streak_length"], "rain.streak_length", 1)
    shot["rain"] = rain

    obstacles = _mapping(shot["obstacles"], {"toggle": {}, "add": [], "extra": []}, "obstacles")
    if not isinstance(obstacles["toggle"], dict):
        raise ValueError("obstacles.toggle must map manifest IDs to booleans")
    for key, value in obstacles["toggle"].items():
        _name(key, "occluder ID")
        _bool(value, f"obstacles.toggle.{key}")
    for key in _list(obstacles["add"], "obstacles.add"):
        _name(key, "occluder ID")
    extras = [_mapping(item, OBSTACLE, "obstacle") for item in _list(obstacles["extra"], "obstacles.extra")]
    for index, item in enumerate(extras, 1):
        _choice(item["kind"], ("pole", "power_line", "tree"), "obstacle.kind")
        item["id"] = _name(item["id"] if item["id"] is not None else f"extra_{index}", "obstacle.id")
        for key in ("x", "y"):
            item[key] = _bounds(item[key], f"obstacle.{key}")
        item["height"] = (_optional(item["height"], "obstacle.height", .1)
                          if item["height"] is not None else {"pole": 5, "power_line": 7, "tree": 5}[item["kind"]])
    obstacles["extra"] = extras
    shot["obstacles"] = obstacles

    hazards = _mapping(shot["hazards"], HAZARDS, "hazards")
    for key in ("motion_blur", "rolling_shutter"):
        _bool(hazards[key], f"hazards.{key}")
    for key in ("shutter", "lens_dirt", "lens_rain_drops", "noise"):
        hazards[key] = _bounds(hazards[key], f"hazards.{key}", 0, 1)
    hazards["shake"] = _bounds(hazards["shake"], "hazards.shake", 0)
    hazards["exposure"] = _bounds(hazards["exposure"], "hazards.exposure", -32, 32)
    for key, alias in LENS_ALIASES.items():
        value = camera[key] if camera[key] is not None else hazards[alias]
        camera[key] = (_bool(value, f"camera.{key}") if key == "rolling_shutter"
                       else _bounds(value, f"camera.{key}", 0, 1))
        hazards[alias] = camera[key]
    camera["readout_ms"] = _bounds(camera["readout_ms"], "camera.readout_ms", 0)
    shot["hazards"] = hazards
    return shot


def _path(path, names, label):
    if isinstance(path, list) and path:
        return
    _choice(path, names, label)


def _distractors(value):
    result = _mapping(_expand("distractors", value), {"birds": {}, "flying": [], "legacy": []}, "distractors")
    birds = _mapping(result["birds"], BIRDS, "distractors.birds")
    _integer(birds["count"], "birds.count", 0)
    _choice(birds["species"], BIRD_SIZES, "birds.species")
    birds["size"] = _optional(birds["size"], "birds.size", .001)
    _bool(birds["flock"], "birds.flock")
    _path(birds["path"], ("random", "crossing", "hover", "orbit"), "birds.path")
    result["birds"] = birds
    result["flying"] = [_mapping(item, FLYING, "flying distractor")
                        for item in _list(result["flying"], "distractors.flying")]
    for item in result["flying"]:
        _choice(item["kind"], ("leaf", "plastic_bag"), "flying.kind")
        _integer(item["count"], "flying.count", 0)
        item["size"] = _optional(item["size"], "flying.size", .001)
        _path(item["path"], ("random", "crossing", "hover", "orbit"), "flying.path")
    for item in _list(result["legacy"], "distractors.legacy"):
        _choice(item, DISTRACTORS, "legacy distractor")
    return result


def _environment(value):
    env = _mapping(value, ENV, "env")
    env = {key: value for key, value in env.items() if value is not None}
    for key in ("preset", "time_of_day", "hdri_name"):
        if key in env:
            _name(env[key], f"env.{key}")
    if "sky" in env:
        _choice(env["sky"], ("auto", "hdri", "procedural", "nishita"), "env.sky")
    if "sun_from_hdri" in env:
        _bool(env["sun_from_hdri"], "env.sun_from_hdri")
    if "sun_color" in env:
        env["sun_color"] = _rgb(env["sun_color"], "env.sun_color")
    limits = {"sun_elev": (-90, 90), "sun_elevation_deg": (-90, 90), "sun_angle_deg": (0, 180),
              "hdri_strength": (0, None), "sun_strength": (0, None), "fog_density": (0, .05),
              "fog": (0, 1), "haze": (0, 1), "clouds": (0, 1), "rain": (0, 1),
              "rain_intensity": (0, 1), "wind": (0, None), "tree_sway": (0, None),
              "wind_sway_deg": (0, None), "wind_freq_hz": (0, None),
              "exposure": (-32, 32), "sun_azimuth_deg": (None, None),
              "hdri_rotation_deg": (None, None)}
    for key in limits.keys() & env.keys():
        env[key] = _bounds(env[key], f"env.{key}", *limits[key])
    return env
