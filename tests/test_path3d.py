import math

import cv2
import numpy as np
import pytest

from synth.path3d import (
    Camera,
    MAX_ACCEL_MPS2,
    MAX_TURN_RAD_S,
    choose_pass_behind_target,
    plan_path,
)


@pytest.fixture
def scene():
    f = 960 / math.tan(math.radians(30))
    pitch = math.degrees(math.atan((540 - 410) / f))
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    # A tapered silhouette leaves visible sky inside the bounding box.
    cv2.fillConvexPoly(mask, np.array([(795, 450), (825, 235), (900, 190),
                                     (1000, 250), (990, 450)]), 255)
    sky = 255 - mask
    sky[410:] = 0
    return {
        "size": [1920, 1080],
        "camera": dict(f_px=f, cx=960, cy=540, h_cam=1.6, horizon_y=410, pitch_deg=pitch),
        "sky_mask": sky,
        "obstacles": [
            dict(id=1, type="tree", mask=mask, bbox=[795, 190, 206, 261],
                 dist_m=42, width_m=206 * 42 / f, height_m=261 * 42 / f),
        ],
    }


def test_projection_round_trip(scene):
    camera = Camera.from_scene(scene)
    points = np.array([[-4., 2., 20.], [8., 4., 50.], [0., 0., 120.]])
    u, v, depth = camera.project(points)
    np.testing.assert_allclose(camera.unproject(u, v, depth), points, atol=1e-12)
    assert v[-1] == pytest.approx(camera.horizon_y)
    np.testing.assert_allclose(camera.pixel_size(0.5, depth), camera.f_px * 0.5 / depth, rtol=0.01)
    left = points - [0.25, 0, 0]
    right = points + [0.25, 0, 0]
    np.testing.assert_allclose(camera.project(right)[0] - camera.project(left)[0],
                               camera.pixel_size(0.5, depth), rtol=0.01)


def _in_frame(scene, u, v):
    width, height = scene["size"]
    return (u >= 0) & (u < width) & (v >= 0) & (v < height)


@pytest.mark.parametrize("seed", [0, 7, 19])
def test_free_path(scene, seed):
    camera = Camera.from_scene(scene)
    fps, speed = 30, 12
    path = plan_path(scene, np.random.default_rng(seed), 180, fps, 0.5, speed, "free")
    assert path.shape == (180, 3)
    u, v, _ = camera.project(path)
    visible = _in_frame(scene, u, v)
    assert visible.mean() >= 0.85
    sky = scene["sky_mask"]
    assert np.count_nonzero(sky[v[visible].astype(int), u[visible].astype(int)]) > len(path) / 2
    velocity = np.diff(path, axis=0) * fps
    np.testing.assert_allclose(np.linalg.norm(velocity, axis=1), speed, rtol=0.01)
    assert (np.linalg.norm(np.diff(velocity, axis=0), axis=1) * fps).max() <= MAX_ACCEL_MPS2
    headings = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    angles = np.arccos(np.clip((headings[1:] * headings[:-1]).sum(axis=1), -1, 1))
    assert angles.max() * fps <= MAX_TURN_RAD_S


@pytest.mark.parametrize("seed, speed", [(1, 10), (7, 15), (4, 25)])
def test_pass_behind(scene, seed, speed):
    rng = np.random.default_rng(seed)
    target = choose_pass_behind_target(scene, rng)
    assert target is scene["obstacles"][0]
    camera = Camera.from_scene(scene)
    path = plan_path(scene, rng, 180, 30, 0.5, speed, "pass_behind", target)
    u, v, depth = camera.project(path)
    x, y, width, height = target["bbox"]
    inside_bbox = (x <= u) & (u < x + width) & (y <= v) & (v < y + height)
    assert inside_bbox.any()
    assert np.all(path[inside_bbox, 2] > target["dist_m"] + 3)
    mask = target["mask"]
    radius = camera.pixel_size(0.5, depth) / 2
    # Measure mask coverage directly on the projected drone footprint.
    full, partial = [], []
    grid_y, grid_x = np.mgrid[:mask.shape[0], :mask.shape[1]]
    for px, py, r in zip(u, v, radius):
        x0, x1 = max(0, math.floor(px - r)), min(mask.shape[1], math.ceil(px + r) + 1)
        y0, y1 = max(0, math.floor(py - r)), min(mask.shape[0], math.ceil(py + r) + 1)
        region = np.s_[y0:y1, x0:x1]
        footprint = (grid_x[region] - px)**2 + (grid_y[region] - py)**2 <= r**2
        covered = mask[region][footprint] > 0
        full.append(covered.size > 0 and covered.all())
        partial.append(covered.any() and not covered.all())
    hidden = np.flatnonzero(full)
    assert hidden.size
    runs = np.split(hidden, np.flatnonzero(np.diff(hidden) > 1) + 1)
    assert max(map(len, runs)) <= 45
    assert any(partial[:hidden[0]]) and any(partial[hidden[-1] + 1:])
    assert not full[0] and not partial[0] and not full[-1] and not partial[-1]


def test_exit_return(scene):
    camera = Camera.from_scene(scene)
    path = plan_path(scene, np.random.default_rng(2), 180, 30, 0.5, 12, "exit_return")
    u, v, _ = camera.project(path)
    visible = _in_frame(scene, u, v)
    assert visible[0] and visible[-1]
    assert (~visible).any()


@pytest.mark.parametrize("mode", ["free", "pass_behind", "exit_return"])
def test_flight_bounds(scene, mode):
    camera = Camera.from_scene(scene)
    path = plan_path(scene, np.random.default_rng(3), 180, 30, 0.5, 10, mode)
    assert np.all(path[:, 1] + camera.h_cam > 3)
    assert np.all((5 <= path[:, 2]) & (path[:, 2] <= 250))



def test_pitch_convention_matches_horizon(scene):
    # horizon_y above the centre means the optical axis points below level:
    # the centre pixel sees the ground, and level rays land on the horizon row.
    camera = Camera.from_scene(scene)
    pitch = math.radians(camera.pitch_deg)
    ground = [0, -camera.h_cam, camera.h_cam / math.tan(pitch)]
    assert camera.project(ground)[1] == pytest.approx(camera.cy)
    assert camera.project([0, 0, 80])[1] == pytest.approx(camera.horizon_y)
    assert camera.project([0, 5, 80])[1] < camera.horizon_y


@pytest.mark.parametrize("frames, fps", [(2, 1), (6, 2)])
def test_free_path_speed_at_low_fps(scene, frames, fps):
    speed = 5
    for seed in range(8):
        path = plan_path(scene, np.random.default_rng(seed), frames, fps, 0.5, speed, "free")
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1) * fps
        np.testing.assert_allclose(steps, speed, rtol=0.01)


def test_pass_behind_crosses_one_branch_of_wide_silhouette(scene):
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[100:400, 450:511] = 255
    mask[100:400, 1600:1661] = 255
    mask[100:106, 450:1661] = 255
    target = dict(scene["obstacles"][0], mask=mask, bbox=[450, 100, 1211, 300])
    scene["obstacles"] = [target]
    path = plan_path(scene, np.random.default_rng(0), 90, 30, 0.5, 10, "pass_behind", target)
    u, v, _ = Camera.from_scene(scene).project(path)
    covered = mask[np.rint(v).astype(int), np.clip(np.rint(u), 0, 1919).astype(int)] > 0
    assert covered.any() and not covered[0] and not covered[-1]


def test_pass_behind_counts_nearer_neighbours_and_fails_fast(scene):
    target = scene["obstacles"][0]
    wall = dict(target, id=2, type="building", dist_m=25, mask=255 - target["mask"],
                bbox=[0, 0, 1920, 1080])
    scene["obstacles"].append(wall)
    with pytest.raises(ValueError):
        plan_path(scene, np.random.default_rng(0), 180, 30, 0.5, 10, "pass_behind", target)


def _flat_scene():
    f = 960 / math.tan(math.radians(30))
    return {
        "size": [1920, 1080],
        "camera": dict(f_px=f, cx=960, cy=540, h_cam=1.6, horizon_y=540, pitch_deg=0.0),
        "obstacles": [],
    }


@pytest.mark.parametrize("target_width", [1, 4])
def test_pass_behind_centre_crosses_requested_target_not_only_neighbour(target_width):
    scene = _flat_scene()
    left = 913 - target_width
    own = np.zeros((1080, 1920), dtype=np.uint8)
    own[200:604, left:913] = 255
    target = dict(id=1, type="tree", dist_m=42, mask=own, bbox=[left, 200, target_width, 404])
    neighbour = np.zeros_like(own)
    neighbour[200:647, 913:1009] = 255
    scene["obstacles"] = [
        target, dict(id=2, type="tree", dist_m=25, mask=neighbour, bbox=[913, 200, 96, 447])]
    camera = Camera.from_scene(scene)
    found = 0
    for seed in range(6):
        try:
            path = plan_path(scene, np.random.default_rng(seed), 180, 30, 0.5, 10,
                             "pass_behind", target)
        except ValueError:
            continue
        found += 1
        u, v, _ = camera.project(path)
        on_target = (u >= left - 0.5) & (u < 912.5) & (v >= 199.5) & (v < 603.5)
        assert on_target.any(), f"seed {seed}: no sampled centre on the target mask"
        assert np.all(path[on_target, 2] > target["dist_m"] + 3)
    if target_width > 1:
        assert found, "a 4 px target beside a wide neighbour must stay plannable"


def test_pass_behind_rejects_thin_branches_quickly():
    import time

    scene = _flat_scene()
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[220:316, 8:1913:16] = 255
    mask[220, 8:1913] = 255
    target = dict(id=1, type="tree", dist_m=42, mask=mask, bbox=[8, 220, 1905, 96])
    scene["obstacles"] = [target]
    start = time.perf_counter()
    with pytest.raises(ValueError):
        plan_path(scene, np.random.default_rng(0), 180, 30, 0.5, 10, "pass_behind", target)
    assert time.perf_counter() - start <= 2


def test_free_paths_reach_close_range_and_real_width_spread(scene):
    camera = Camera.from_scene(scene)
    rng = np.random.default_rng(11)
    widths, depths = [], []
    for _ in range(30):
        wing = rng.uniform(0.3, 0.6)
        path = plan_path(scene, rng, 90, 30, wing, rng.uniform(1, 3), rng.choice(["free", "exit_return"]))
        depths.append(path[:, 2].min())
        widths.append(np.median(camera.f_px * wing / path[:, 2]))
    assert min(depths) >= 5          # lowered from 15 m
    assert min(depths) < 15          # close flights now occur
    assert np.percentile(widths, 90) > 60   # px: real p90 is 138
