"""Build deterministic paths and factor settings for the Blender render job."""

from dataclasses import asdict, replace
from math import cos, sin, tau
from random import Random

from synth3d.preset import MODELS
from synth3d.shot_schema import BIRD_SIZES, WINGSPANS
from synth3d.shotpath import Camera, resolve_paths, sample_path


def named_path(move, seconds, index, camera, objects, rng):
    def pos(t, x, y, depth):
        return {"at": t * seconds, "pos": [min(.98, max(.02, x)), min(.98, max(.02, y))],
                "dist_m": depth}

    depth = 16 + 3 * (index % 5)
    y = .17 + .065 * (index // 2 % 5)
    direction = 1 if index % 2 == 0 else -1
    start, end = .5 - direction * .32, .5 + direction * .32
    if move in ("behind_hut", "through_crown"):
        key, prefix = ("behind", "house") if move == "behind_hut" else ("through_tree", "tree")
        preferred = "house_2" if key == "behind" else "tree_2"
        candidates = [preferred, *sorted(objects)]
        for target in candidates:
            if target not in objects or not (prefix in target or (key == "behind" and "hut" in target)):
                continue
            obj = objects[target]
            try:
                x, y, z = camera.project(obj.get("aim", obj["position"]))
            except ValueError:
                continue
            if .02 < x < .98 and .02 < y < .98:
                back = camera.project(obj["position"])[2]
                radius = sum(abs(axis) * size / 2 for axis, size in zip(camera.forward, obj["size"]))
                depth = max(z, back + radius) + 2 + index
                return [pos(0, x - direction * .32, y, depth),
                        {"at": .5 * seconds, key: target, "dist_m": depth},
                        pos(1, x + direction * .32, y, depth)]
        raise ValueError(f"{move} needs a visible {prefix} in the manifest")
    if move == "exit_reenter":
        side = "right" if direction > 0 else "left"
        return [pos(0, .5, y, depth), {"at": seconds * .4, "exit": side},
                {"at": seconds * .6, "exit": side}, {"at": seconds * .8, "enter": side},
                pos(1, .5, y, depth)]
    if move == "hover":
        return [pos(0, .42 + .08 * (index % 4), y, depth)]
    if move == "orbit":
        return [pos(i / 8, .5 + .19 * cos(tau * i / 8), y + .095 * sin(tau * i / 8),
                    depth + 2 * sin(tau * i / 8)) for i in range(9)]
    if move == "random":
        y = rng.uniform(.12, .45)
        depth = rng.uniform(9, 32)
        return [pos(i / 4, .15 + i * .175 if direction > 0 else .85 - i * .175,
                    y + rng.uniform(-.08, .08), depth + rng.uniform(-2, 2)) for i in range(5)]
    return [pos(0, start, y, depth), pos(1, end, y, depth)]


def _drone_paths(shot, camera, objects):
    drones = []
    for index, drone in enumerate(shot["drones"]):
        path = drone["path"]
        named = isinstance(path, str)
        if named:
            path = named_path(path, shot["seconds"] - drone["start_time"],
                              index, camera, objects, Random(shot["seed"]))
        drones.append({**drone, "path": path, "named_path": named,
                       "named_move": drone["path"] if named else None})
    return resolve_paths(drones, camera, objects, shot["seconds"]), drones


def plan_factors(shot, camera, objects, times):
    paths, drones = _drone_paths(shot, camera, objects)
    airframes = []
    seed = shot["seed"]
    model_rng = Random(seed)
    models = ["x500", *sorted(set(MODELS) - {"x500"})]
    tail = models[1:]
    model_rng.shuffle(tail)
    models[1:] = tail
    shared_model = next((item["model"] for item in drones if item["model"]), models[0])
    for i, drone in enumerate(drones):
        track_id = drone["id"]
        rng = Random(f"{seed}:drone:{track_id}")
        same = shot["look"] == "same"
        model = shared_model if same else drone["model"] or models[i % len(models)]
        wingspan = (drone["wingspan_m"] or WINGSPANS[model]) * max(
            .01, 1 + rng.uniform(-drone["size_variation"], drone["size_variation"]))
        colour = drone["colour"]
        spread = drone["colour_variation"]
        if spread:
            colour = [min(1, max(0, channel + rng.uniform(-spread, spread)))
                      for channel in (colour or [.45, .45, .45])]
        knots = paths[track_id]
        parked = camera.point(.5, .5, -50)
        start = drone["start_time"]
        first = next((i for i, t in enumerate(times) if t >= start), len(times))
        # The first shutter handle stays parked for delayed tracks only.
        positions = [parked if start > 0 and t < start else sample_path(knots, t) for t in times]
        airframes.append({**{key: drone[key] for key in ("id", "start_time", "speed", "size_variation",
                                                         "colour_variation")},
                          "model": model, "appearance_seed": Random(f"{seed}:shape:{0 if same else track_id}").randrange(2**32),
                          "path": shot["drones"][i]["path"], "colour": colour, "wingspan_m": wingspan,
                          "waypoints": [{"at": knot.time, "position": knot.point} for knot in knots],
                          "positions": positions, "first_frame": first if start else 0})
    return airframes, drones


def distractor_tracks(shot, camera, objects, times):
    specs = shot["distractors"]
    birds = specs["birds"]
    entries = [("bird", birds["size"] or BIRD_SIZES[birds["species"]], birds["path"],
                birds["species"], birds["flock"]) for _ in range(birds["count"])]
    for item in specs["flying"]:
        size = item["size"] or {"leaf": .085, "plastic_bag": .34}[item["kind"]]
        entries.extend((item["kind"], size, item["path"], None, False) for _ in range(item["count"]))
    legacy_sizes = {"bird": .9, "aircraft": 5.2, "insect": .128}
    entries.extend((kind, legacy_sizes[kind], "random", None, False) for kind in specs["legacy"])
    result = []
    for i, (kind, size, path, species, flock) in enumerate(entries):
        index = 0 if flock else i
        rng = Random(f"{shot['seed']}:traffic:{index}")
        points = (named_path(path, shot["seconds"], index, camera, objects, rng)
                  if isinstance(path, str) else path)
        knots = resolve_paths([{"id": 1, "path": points}], camera, objects, shot["seconds"])[1]
        if flock:
            knots = [replace(knot, point=tuple(a + b for a, b in zip(
                knot.point, (0.72 * (i % 5 - 2), .62 * (i // 5), .38 * (i % 3 - 1)))))
                     for knot in knots]
        result.append({"id": f"{kind}_{i + 1}", "kind": kind, "species": species, "size": size,
                       "flock": flock, "path": path, "positions": [sample_path(knots, t) for t in times]})
    return result


def prepare_camera(camera_spec, settings, width, height):
    camera = Camera.from_metadata(camera_spec, width / height)
    if settings["height"] is not None:
        camera = replace(camera, position=(*camera.position[:2], settings["height"]))
    if settings["fov"] is not None:
        camera = replace(camera, hfov_deg=settings["fov"])
    return camera, asdict(camera)


def obstacles_for_shot(obstacles, objects):
    toggles = dict.fromkeys(obstacles["add"], True) | obstacles["toggle"]
    unknown = toggles.keys() - objects.keys()
    if unknown:
        raise ValueError(f"Unknown manifest occluder IDs: {', '.join(sorted(unknown))}")
    anchors = dict(objects)
    for item in obstacles["extra"]:
        name, height = item["id"], item["height"]
        if name in anchors or name.startswith("drone_"):
            raise ValueError(f"Duplicate or reserved occluder ID: {name}")
        size = {"pole": (.22, .22, height), "power_line": (12, .035, .035),
                "tree": (height * .66, height * .66, height)}[item["kind"]]
        z = height if item["kind"] == "power_line" else height / 2
        anchors[name] = {"position": (item["x"], item["y"], z), "size": size}
    return toggles, anchors
