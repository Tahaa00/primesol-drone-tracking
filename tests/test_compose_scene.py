import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from synth import compose_scene as compose
from synth.path3d import Camera


@pytest.fixture
def scene():
    return {
        "camera": dict(f_px=1700, cx=960, cy=540, horizon_y=540, pitch_deg=0, h_cam=1.6),
        "size": [1920, 1080],
        "sky_mask": np.zeros((1080, 1920), dtype=np.uint8),
        "obstacles": [],
    }


def conditions(**overrides):
    return dict(size_px_range=[50, 125], size_px=79, speed_mps=10,
                exit_rate_per_min=60, seconds=12, **overrides)


@pytest.mark.parametrize("fail_relaxed", [False, True])
def test_failed_plans_retry_without_losing_drones(scene, monkeypatch, fail_relaxed):
    calls = []
    original = compose.plan_path

    def fail_in_strict_scene(scene, rng, frames, fps, wing, speed, mode, target):
        calls.append((mode, speed))
        if fail_relaxed or scene.get("sky_mask") is not None:
            raise ValueError("No path in the original planning scene")
        return original(scene, rng, frames, fps, wing, speed, mode, target)

    monkeypatch.setattr(compose, "plan_path", fail_in_strict_scene)
    drones = compose.plan_drones(scene, np.random.default_rng(100001), conditions(),
                                 360, 30, [{"w": 120}] * 3, [True] * 3, 1700)
    assert [d.id for d in drones] == [1, 2, 3]
    assert all(len(d.path) == 360 for d in drones)
    assert {mode for mode, _ in calls} >= {"exit_return", "free"}
    assert len({speed for _, speed in calls}) > 1


@pytest.mark.parametrize(("share", "count", "expected"), [(0.0, 2, 0), (0.01, 2, 1), (0.5, 3, 2)])
def test_close_paths_have_a_short_slow_segment(scene, share, count, expected):
    scene["sky_mask"][:540] = 255
    drones = compose.plan_drones(scene, np.random.default_rng(4), conditions(close_share=share),
                                 360, 30, [{"w": 120}] * count, [False] * count, 1700)
    assert len(drones) == count
    close = [d for d in drones if len(d.path) < 360]
    assert len(close) == expected
    for drone in close:
        assert 60 <= len(drone.path) <= 120
        assert 0 <= drone.start_frame < drone.end_frame < 360
        assert drone.end_frame - drone.start_frame == len(drone.path)
        steps = np.linalg.norm(np.diff(drone.path, axis=0), axis=1) * 30
        assert np.all((1.5 - 1e-6 <= steps) & (steps <= 4 + 1e-6))
        x, y, zc = Camera.from_scene(scene).project(drone.path)
        visible = (0 <= x) & (x < 1920) & (0 <= y) & (y < 1080)
        assert not visible[0] and not visible[-1]
        assert visible.sum() >= 60
        assert 60 <= np.median(1700 * drone.size_m / zc[visible]) <= 130


def test_close_pass_can_end_behind_nearby_obstacle(scene):
    mask = np.zeros_like(scene["sky_mask"])
    mask[140:320, 590:830] = 255
    scene["obstacles"] = [dict(id=7, type="tree", dist_m=9, mask=mask, bbox=[590, 140, 240, 180])]
    (drone,) = compose.plan_drones(scene, np.random.default_rng(4), conditions(close_share=1),
                                   360, 30, [{"w": 120}], [False], 1700)
    x, y, zc = Camera.from_scene(scene).project(drone.path)
    assert drone.mode == "pass_behind" and drone.target == 7
    assert x[0] < 0 or x[0] >= 1920 or y[0] < 0
    assert mask[round(y[-1]), round(x[-1])] == 255
    assert zc[-1] > scene["obstacles"][0]["dist_m"]
    assert 1.5 <= drone.speed_mps <= 4


def test_demo_seed_400007_fallback_stays_in_frame(scene, monkeypatch):
    # The demo run selected forest_09 for clip index 7. Use its cached scene
    # and the job's planning inset when the optional photo assets are present.
    margin = (288, 112)
    scene_dir = next(
        (p / "datasets/synth_assets_foldB_scene/bg_photo_scene"
         for p in Path(__file__).resolve().parents
         if (p / "datasets/synth_assets_foldB_scene/bg_photo_scene/forest_09_scene.json").is_file()),
        None,
    )
    if scene_dir is not None:
        source = json.loads((scene_dir / "forest_09_scene.json").read_text(encoding="utf-8"))
        source["scene_dir"] = str(scene_dir)
        bg = SimpleNamespace(cover=(3840, 2880, 2209, 1656, 0, 207), cb=(1104, 621))
        scene = compose.SceneComposer(source, bg).output_camera_scene(with_masks=True, margin=margin)
    else:
        scene["size"] = [1344, 856]
        scene["camera"].update(f_px=1913, cx=672, cy=428, horizon_y=117, pitch_deg=9.22)
        scene["sky_mask"] = np.zeros((856, 1344), dtype=np.uint8)
        scene["obstacles"] = [dict(type="tree", dist_m=6.0, bbox=[0, 0, 1344, 856])]

    def no_layout(*args):
        raise ValueError("No valid regular path")

    monkeypatch.setattr(compose, "plan_path", no_layout)
    c = dict(size_px_range=[74, 86], size_px=76.43, speed_mps=11.61,
             exit_rate_per_min=1.16, seconds=12, close_share=0.5)
    f_out = 2351.2
    drones = compose.plan_drones(scene, np.random.default_rng(400007), c, 360, 30,
                                 [{"w": 120}] * 2, [True, False], f_out, margin)
    assert len(drones) == 2
    width, height = scene["size"]
    for drone in drones:
        x, y, zc = Camera.from_scene(scene).project(drone.path)
        in_frame = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        assert np.count_nonzero(in_frame & (zc > 0) & (f_out * drone.size_m / zc >= 30)) >= 60
