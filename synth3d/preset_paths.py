"""Translate flat preset settings into the same moves as a directed shot."""

from math import radians, tan

from synth3d.shotpath import Camera


def preset_shot(settings, metadata):
    width, height = settings["width"], settings["height"]
    camera = Camera(**metadata["cameras"][settings["camera"]], aspect=width / height)
    seconds, wingspan = settings["seconds"], settings["wingspan_m"]
    mode, count = settings["path_mode"], settings["n_drones"]
    focal = width / (2 * tan(radians(camera.hfov_deg / 2)))
    depth = settings["distance_m"] or focal * wingspan / settings["size_px"]
    depth = min(300, max(wingspan * 1.4, depth))
    travel = settings["speed_mps"] * seconds

    def pos(t, x, y, distance):
        return {"at": t * seconds, "pos": [max(.015, min(.985, x)), y], "dist_m": distance}

    def pass_behind(name, move, i):
        obj = metadata["objects"][name]
        x, y, z = camera.project(obj["aim"])
        back = camera.project(obj["position"])[2]
        back += sum(abs(axis) * size / 2 for axis, size in zip(camera.forward, obj["size"]))
        distance = max(depth, back + 1.2, z + 1.2)
        span = max(travel * focal / (2 * distance * width), obj["size"][0] * focal / (z * width))
        pivot = .5 + .18 * (i - (count - 1) / 2) / max(1, count - 1)
        # Use the part of the trajectory inside the frustum on the default camera.
        y = max(.015, min(.985, y))
        lead = pos(0, x - span, y, distance)
        trail = pos(1, x + span, y, distance)
        anchor = {"at": pivot * seconds, move: name, "dist_m": distance}
        if move == "behind":
            anchor2 = {**anchor, "at": (pivot + .12) * seconds}
            return [lead, anchor, anchor2, trail]
        return [lead, anchor, trail]

    drones = []
    for i in range(count):
        lane = (i - (count - 1) / 2) * .08
        mid, y = .50 + lane, .21 + lane * .38
        shift = travel * focal / (depth * width) / 2
        if mode == "cross" and i < 2:
            shift = max(.12, shift)
            if i == 0:
                path = [pos(0, .5 - shift, .16, depth), pos(1, .5 + shift, .16, depth)]
            else:
                near = depth * .62
                path = [pos(0, .5 + shift, .16, near),
                        {"at": .5 * seconds, "cross_in_front_of": 1, "dist_m": near},
                        pos(1, .5 - shift, .16, near)]
        elif mode == "pass_behind_house":
            path = pass_behind("house_2", "behind", i)
        elif mode == "pass_behind_tree":
            path = pass_behind("tree_2", "through_tree", i)
        elif mode == "exit_return":
            side = "right" if i % 2 == 0 else "left"
            path = [pos(0, .76 if side == "right" else .24, y, depth),
                    {"at": .40 * seconds, "exit": side, "dist_m": depth},
                    {"at": .60 * seconds, "exit": side, "dist_m": depth},
                    {"at": .78 * seconds, "enter": side, "dist_m": depth},
                    pos(1, mid, y, depth)]
        else:
            path = [pos(0, mid - shift, y, depth), pos(1, mid + shift, y, depth)]
        drones.append({"id": i + 1, "model": settings["model"],
                       "wingspan_m": wingspan, "path": path})
    return {"scene": "base_village", "camera": settings["camera"], "seconds": seconds,
            "scenario": mode, "fps": settings["fps"], "engine": settings["engine"],
            "distractors": settings["distractors"], "drones": drones}
