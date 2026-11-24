"""synthue.plan: plan.json from a synth3d shot, no Unreal/Blender."""

import json
from math import cos, radians, sin
from pathlib import Path

import pytest

from synthue.plan import make_plan, pose_camera

SHOT = Path(__file__).resolve().parents[1] / "synth3d" / "shots" / "crossing.yaml"
TOP = {"version", "fps", "frames", "resolution", "seed", "camera", "env", "world", "drones",
       "distractors", "post", "conditions"}


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    out = tmp_path_factory.mktemp("plan")
    result = make_plan(SHOT, out, frames=8, res="640x360")
    assert json.loads((out / "plan.json").read_text(encoding="utf-8")) == result
    return result


def test_schema_keys(plan):
    assert TOP <= plan.keys()
    assert plan["resolution"] == [640, 360] and plan["frames"] == 8
    assert {"pos", "yaw_deg", "pitch_deg", "roll_deg", "hfov_deg", "track"} <= plan["camera"].keys()
    assert {"preset", "sun_elev_deg", "sun_azimuth_deg", "sun_strength", "sun_color", "fog_density",
            "clouds", "rain", "snow", "hdri", "exposure_ev"} <= plan["env"].keys()
    assert {"ground", "trees", "obstacles"} <= plan["world"].keys()
    assert {"rolling_shutter", "readout_ms", "noise", "lens_dirt", "lens_drops", "motion_blur",
            "shake"} <= plan["post"].keys()
    assert plan["camera"]["pos"] == [0, 0, 1.6] and plan["camera"]["hfov_deg"] == 60


def test_tracks_match_frames(plan):
    assert [d["id"] for d in plan["drones"]] == [1, 2]
    for drone in plan["drones"]:
        assert len(drone["track"]) == plan["frames"]
        assert all(len(p) == 4 for p in drone["track"])
    assert plan["world"]["trees"] and all(
        15 <= (t["x"] ** 2 + t["y"] ** 2) ** .5 <= 150.01 for t in plan["world"]["trees"])


def test_deterministic(tmp_path):
    a = make_plan(SHOT, tmp_path / "a", frames=4)
    b = make_plan(SHOT, tmp_path / "b", frames=4)
    assert a == b


def test_pose_round_trip_view_point_is_image_centre(plan):
    cam = plan["camera"]
    for roll in (0, 20):
        camera = pose_camera(cam["pos"], cam["yaw_deg"], cam["pitch_deg"], roll, cam["hfov_deg"], 16 / 9)
        yaw, pitch = radians(cam["yaw_deg"]), radians(cam["pitch_deg"])
        target = [c + 30 * v for c, v in zip(cam["pos"], (cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch)))]
        x, y, depth = camera.project(target)
        assert (x, y) == pytest.approx((.5, .5), abs=1e-9) and depth == pytest.approx(30)


def test_plan_camera_matches_synth3d_projection(plan):
    """A point projects to the same pixel with the plan pose as with synth3d's own camera."""
    from synthue.plan import camera_spec
    from synth3d.shotpath import Camera
    spec = camera_spec("cam_street")
    ref = Camera.from_metadata(spec, 16 / 9)
    cam = plan["camera"]
    mine = pose_camera(cam["pos"], cam["yaw_deg"], cam["pitch_deg"], cam["roll_deg"], cam["hfov_deg"], 16 / 9)
    point = (3.0, 18.0, 9.0)
    assert mine.project(point) == pytest.approx(ref.project(point), abs=1e-6)
