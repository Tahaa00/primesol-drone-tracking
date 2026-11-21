"""Shot factor defaults, nested overrides and deterministic planning."""

from math import dist

import pytest

from synth3d.shot import plan_shot, read_shot
from synth3d.shot_schema import MOVES
from synth3d.shotpath import Camera


CAMERA = Camera((0, 0, 1.6), (1, 0, 0), (0, 0, 1), (0, 1, 0), 60, 16 / 9)
SCENE = {"cameras": {"cam_street": vars(CAMERA)}, "objects": {
    "house_2": {"position": (0, 18, 2.5), "size": (5, 5, 5)},
    "tree_2": {"position": (-4, 11, 1.5), "size": (2, 2, 3), "aim": (-4, 11, 2.1)},
}}


def test_empty_shot_has_renderable_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.touch()
    shot = read_shot(path)
    result = plan_shot(shot, "empty", SCENE, preview=True)
    assert result["seed"] == 1
    assert (result["width"], result["height"], result["fps"], result["seconds"]) == (640, 360, 24, 4)
    assert result["drones"][0]["model"] == "x500"
    assert result["rain"] == {"intensity": 0, "streak_length": 12}
    assert result["env"] == {}
    assert result["distractor_tracks"] == []
    assert result["occluder_toggles"] == {}


def test_overrides_reach_plan_and_preserve_legacy_values(tmp_path):
    path = tmp_path / "shot.yaml"
    path.write_text("camera: cam_street\nseconds: 5\nfps: 12\ndrones: 2\n", encoding="utf-8")
    config = read_shot(path, [
        "drones=4", "drones.0.airframe=hex", "drones.1.size=0.7", "drones.1.start_time=1",
        "drones.1.colour_variation=0.2", "look=same", "rain=0.5", "rain.streak_length=9",
        "camera.duration=3", "fps=20", "camera.resolution=[320,180]", "camera.fov=50",
        "camera.height=2", "obstacles.add=[tree_2]", "obstacles.toggle.house_2=false",
        "distractors.birds.count=3", "distractors.birds.flock=true",
        "distractors.flying=[{kind: plastic_bag}]", "hazards.rolling_shutter=true",
    ])
    result = plan_shot(config, "mixed", SCENE, frames=4)
    assert result == plan_shot(config, "mixed", SCENE, frames=4)
    assert (result["width"], result["height"], result["fps"], result["seconds"]) == (320, 180, 20, 3)
    assert result["projection"]["hfov_deg"] == 50
    assert result["projection"]["position"][2] == 2
    assert result["rain"] == {"intensity": .5, "streak_length": 9}
    assert result["occluder_toggles"] == {"tree_2": True, "house_2": False}
    assert result["hazards"]["rolling_shutter"] is True
    assert {drone["model"] for drone in result["drones"]} == {"hex"}
    assert len({drone["appearance_seed"] for drone in result["drones"]}) == 1
    delayed = result["drones"][1]
    assert delayed["first_frame"] == 2
    assert delayed["wingspan_m"] == .7
    assert delayed["waypoints"][0]["at"] == 1
    assert delayed["positions"][1][1] < 0 < delayed["positions"][2][1]
    props = result["distractor_tracks"]
    assert [item["kind"] for item in props] == ["bird"] * 3 + ["plastic_bag"]
    assert dist(props[0]["positions"][1], props[1]["positions"][1]) == pytest.approx(
        dist(props[0]["positions"][2], props[1]["positions"][2]))
    revised = plan_shot({**config, "seed": 2}, "mixed", SCENE, frames=4)
    assert revised["drones"][1]["colour"] != delayed["colour"]
    assert revised["distractor_tracks"][0]["positions"] != props[0]["positions"]


@pytest.mark.parametrize("move", MOVES)
def test_named_moves_produce_usable_paths(move):
    result = plan_shot({"drones": [{"path": move, "speed": 8}]}, "test", SCENE, frames=5)
    track = result["drones"][0]
    assert len(track["positions"]) == 7
    knots = track["waypoints"]
    if len(knots) > 1:
        length = sum(dist(a["position"], b["position"]) for a, b in zip(knots, knots[1:]))
        assert length / (knots[-1]["at"] - knots[0]["at"]) == pytest.approx(8)


@pytest.mark.parametrize(("override", "error"), [
    ("drones=0", "drones"),
    ("drones=[{id: 1}, {id: 1}]", "unique"),
    ("drones.0.speed=-2", "drone.speed"),
    ("drones.0.start_time=4", "before the end"),
    ("drones.0.path=unknown", "drone.path"),
    ("drones.0.colour=[1,0,2]", "drone.colour"),
    ("drones.1.model=hex", "invalid path"),
    ("camera.resolution=321x180", "resolution"),
    ("camera.fps=false", "camera.fps"),
    ("rain=1.2", "rain.intensity"),
    ("env.sun_elev=.nan", "finite"),
    ("hazards.motion_blur=1", "true or false"),
    ("distractors.birds.species=unknown", "birds.species"),
    ("obstacles.toggle.house_2=1", "true or false"),
    ("camera.duraton=3", "Unknown"),
])
def test_invalid_factor_overrides(tmp_path, override, error):
    path = tmp_path / "invalid.yaml"
    path.touch()
    with pytest.raises(ValueError, match=error):
        read_shot(path, [override])
