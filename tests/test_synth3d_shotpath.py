"""Shot directions resolve to camera-space relationships without bpy."""

from math import sqrt
from pathlib import Path

import pytest

from synth3d.shot import plan_shot, read_shot
from synth3d.shotpath import Camera, resolve_paths, sample_path


CAM = Camera((0, 0, 1.6), (1, 0, 0), (0, 0, 1), (0, 1, 0), 60, 16 / 9)
OBJECTS = {
    "house_2": {"position": (0, 21, 2.6), "size": (8, 5, 5.2), "aim": (0, 21, 2)},
    "tree_1": {"position": (4, 11, 2), "size": (5, 6, 4), "aim": (4, 11, 3)},
    "tree_2": {"position": (-5, 11.5, 1.5), "size": (2, 2, 3), "aim": (-5, 11.5, 2.13)},
}


def test_camera_60_degrees_altitude_and_projection_inverse():
    point = CAM.point(1, .5, 10, 4)
    assert point == pytest.approx((10 / sqrt(3), 10, 4))
    x, y, depth = CAM.project(point)
    assert x == pytest.approx(1) and y < .5 and depth == 10
    assert CAM.point(x, y, depth) == pytest.approx(point)


@pytest.mark.parametrize(("mode", "depth"), [("cross_in_front_of", 12), ("cross_behind", 28)])
def test_cross_has_same_screen_position_and_different_depth(mode, depth):
    spec = [
        {"id": 5, "path": [{"at": 1, mode: 19, "dist_m": depth}]},
        {"id": 19, "path": [{"at": 0, "pos": [.10, .20], "dist_m": 20},
                            {"at": 2, "pos": {"x": .85, "y": .55}, "dist_m": 20}]},
    ]
    paths = resolve_paths(spec, CAM, OBJECTS, 2)
    p1 = CAM.project(sample_path(paths[19], 1))
    p2 = CAM.project(sample_path(paths[5], 1))
    assert p1 == pytest.approx((.475, .375, 20))
    assert p2 == pytest.approx((*p1[:2], depth))


def test_behind_and_through_tree_resolve_beyond_the_far_side():
    path = [{"at": 0, "behind": "house_2"}, {"at": 1, "through_tree": "tree_1"}]
    result = resolve_paths([{"id": 1, "path": path}], CAM, OBJECTS, 1)[1]
    for knot, obj in zip(result, OBJECTS.values()):
        actual = CAM.project(knot.point)
        assert actual[:2] == pytest.approx(CAM.project(obj["aim"])[:2])
        assert actual[2] > obj["position"][1] + obj["size"][1] / 2


def test_exit_top_enter_right_and_speed_timing():
    path = [{"pos": "center", "dist_m": 20, "alt_m": 4}, {"at": 1, "exit": "top"},
            {"at": 2, "enter": "right"}, {"pos": "right", "speed": 5}]
    knots = resolve_paths([{"id": 1, "path": path}], CAM, {}, 4)[1]
    assert CAM.project(knots[1].point)[1] < 0
    assert CAM.project(knots[2].point)[0] == pytest.approx(.92)
    assert knots[3].time == pytest.approx(2 + .17 * 40 / sqrt(3) / 5)


def test_smooth_hold_and_no_position_overshoot():
    path = [{"at": t, "pos": pos} for t, pos in enumerate(["left", "center", "center", "right"])]
    knots = resolve_paths([{"id": 1, "path": path}], CAM, {}, 3)[1]
    assert sample_path(knots, 1.5) == knots[1].point
    left = CAM.project(sample_path(knots, .999))[0]
    assert .49999 < left < .5
    assert CAM.project(sample_path(knots, 2.001))[0] > .5


def test_invalid_references_and_depth_fail_usefully():
    with pytest.raises(ValueError, match="Cyclic"):
        resolve_paths([{"id": 1, "path": [{"at": 0, "cross_behind": 1}]}], CAM, {}, 1)
    with pytest.raises(ValueError, match="Unknown occluder"):
        resolve_paths([{"id": 1, "path": [{"at": 0, "behind": "missing"}]}], CAM, {}, 1)
    with pytest.raises(ValueError, match="dist_m must be at least"):
        resolve_paths([{"id": 1, "path": [{"at": 0, "behind": "house_2", "dist_m": 3}]}], CAM, OBJECTS, 1)


@pytest.mark.parametrize("name", ["crossing", "behind_house", "through_tree"])
def test_example_yaml_plans_short_clips(name):
    path = Path(__file__).resolve().parents[1] / "synth3d" / "shots" / f"{name}.yaml"
    cameras = {"cam_street": {key: value for key, value in vars(CAM).items() if key != "aspect"}}
    scene = {"cameras": cameras, "objects": OBJECTS}
    for count in (1, 11):
        result = plan_shot(read_shot(path), name, scene, (640, 360), frames=count)
        assert result["n_frames"] == count
        assert len(result["drones"][0]["positions"]) == count + 2


def test_shot_env_yaml_and_ordered_cli_overrides_reach_plan(tmp_path):
    path = tmp_path / "light.yaml"
    path.write_text("""\
scene: base_village
seconds: 1
fps: 10
env: {preset: dusk, fog: 0.3, sun_elev: 8}
drones: [{id: 1, path: [{pos: center}]}]
""", encoding="utf-8")
    shot = read_shot(path, ["env.sun_elev=10", "env.sun_elev=12", "env.sun_from_hdri=false"])
    camera = {key: value for key, value in vars(CAM).items() if key != "aspect"}
    plan = plan_shot(shot, "light", {"cameras": {"cam_street": camera}, "objects": {}}, (640, 360))
    assert plan["env"] == {"preset": "dusk", "fog": .3, "sun_elev": 12, "sun_from_hdri": False}
    assert read_shot(path, ["seconds=2"])["camera"]["duration"] == 2


def test_world_manifest_camera_and_split_tree_names():
    spec = {"position": (0, 0, 1.6), "yaw_deg": 90, "pitch_deg": 0, "roll_deg": 0, "hfov_deg": 60,
            "blender_object": "Street Camera"}
    objects = {"tree_07_crown": OBJECTS["tree_1"], "tree_07_trunk": OBJECTS["tree_2"]}
    shot = {"scene": "world_village", "seconds": 2, "fps": 10, "drones": [{"id": 1, "path": [
        {"at": 0, "behind": "tree_07"}, {"at": 2, "through_tree": "tree_07"}]}]}
    result = plan_shot(shot, "tree", {"cameras": {"cam_street": spec}, "objects": objects}, (640, 360))
    assert result["blender_camera"] == "Street Camera"
    knots = result["drones"][0]["waypoints"]
    for knot, name in zip(knots, ("tree_07_trunk", "tree_07_crown")):
        assert CAM.project(knot["position"])[:2] == pytest.approx(CAM.project(objects[name]["aim"])[:2])
