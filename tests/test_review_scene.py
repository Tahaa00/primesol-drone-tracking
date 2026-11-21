"""Reproductions for the metric scene and foreground matte review."""

import math
import statistics
import time

import numpy as np
import pytest

from synth.matte import foreground_matte
from synth.path3d import Camera, plan_path


def _scene(horizon=540):
    focal_length = 960 / math.tan(math.radians(30))
    return {
        "size": [1920, 1080],
        "camera": dict(
            f_px=focal_length, cx=960, cy=540, h_cam=1.6, horizon_y=horizon,
            pitch_deg=math.degrees(math.atan((540 - horizon) / focal_length)),
        ),
        "obstacles": [],
    }


def _obstacle(scene, mask, bbox, *, dist=42, base_visible=True):
    _, y, width, height = bbox
    metres_per_pixel = dist / scene["camera"]["f_px"]
    obstacle = dict(
        id=len(scene["obstacles"]) + 1, type="tree", dist_m=dist,
        dist_range_m=[dist, dist], bbox=bbox,
        width_m=width * metres_per_pixel, height_m=height * metres_per_pixel,
        base_y=y + height - 1 if base_visible else None,
        estimated=not base_visible, mask=mask,
    )
    scene["obstacles"].append(obstacle)
    return obstacle


def test_positive_pitch_centers_downward_ray():
    camera = Camera.from_scene(_scene(horizon=410))
    pitch = math.radians(camera.pitch_deg)
    downward_ray = [0, -100 * math.sin(pitch), 100 * math.cos(pitch)]
    u, v, _ = camera.project(downward_ray)
    assert u == pytest.approx(camera.cx)
    assert v == pytest.approx(camera.cy)


def test_pass_behind_can_cross_one_branch_of_wide_silhouette():
    scene = _scene()
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[180:604, 450:511] = 255
    mask[180:604, 1600:1661] = 255
    mask[180:186, 450:1661] = 255
    obstacle = _obstacle(scene, mask, [450, 180, 1211, 424])
    camera = Camera.from_scene(scene)
    frames, fps, wingspan, speed = 90, 30, 0.5, 10

    # Independently verify a level constant-speed crossing of the left branch.
    scale = 16
    depth = camera.f_px / scale
    u = 480 + (np.arange(frames) - (frames - 1) / 2) * speed / fps * scale
    row = 300
    radius = wingspan * scale / 2
    columns = np.arange(1920)
    footprint = abs(u[:, None] - columns) <= radius
    covered = (footprint & (mask[row] == 255)).sum(axis=1)
    hidden = np.flatnonzero(covered == footprint.sum(axis=1))
    partial = (covered > 0) & (covered < footprint.sum(axis=1))
    assert 0 < len(hidden) / fps <= 1.5
    assert partial[:hidden[0]].any() and partial[hidden[-1] + 1:].any()
    assert covered[0] == covered[-1] == 0
    assert radius < u.min() < u.max() < 1920 - radius
    assert depth > obstacle["dist_m"] + 3
    assert (camera.cy - row) / scale + camera.h_cam > 3

    path = plan_path(
        scene, np.random.default_rng(0), frames, fps, wingspan, speed,
        "pass_behind", obstacle,
    )
    assert path.shape == (frames, 3)


def test_free_path_keeps_requested_speed_at_low_fps():
    scene = _scene()
    scene["sky_mask"] = np.full((1080, 1920), 255, dtype=np.uint8)
    frames, fps, speed = 2, 1, 5
    path = plan_path(scene, np.random.default_rng(0), frames, fps, 0.5, speed, "free")
    measured = np.linalg.norm(path[1] - path[0]) * fps
    assert measured == pytest.approx(speed, rel=0.01)


def test_pass_behind_counts_hidden_frames_under_neighboring_obstacle():
    scene = _scene()
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[200:604, 912:1009] = 255
    target = _obstacle(scene, mask, [912, 200, 97, 404])
    # A foreground structure surrounds a window through which the target is seen.
    surround = _obstacle(
        scene, 255 - mask, [0, 0, 1920, 1080], dist=25, base_visible=False,
    )
    surround["type"] = "building"
    fps, wingspan = 30, 0.5
    try:
        path = plan_path(
            scene, np.random.default_rng(0), 180, fps, wingspan, 10,
            "pass_behind", target,
        )
    except ValueError:
        return  # No observable crossing exists in this scene.

    camera = Camera.from_scene(scene)
    u, v, depth = camera.project(path)
    radius = camera.pixel_size(wingspan, depth) / 2
    footprint_in_frame = (u >= radius) & (u < 1920 - radius) & (v >= radius) & (v < 1080 - radius)
    # The two disjoint masks cover every pixel. Every frame with the full footprint
    # in view is fully hidden when the drone is behind both obstacles.
    assert np.all(np.maximum(mask, surround["mask"]) == 255)
    hidden = np.flatnonzero(footprint_in_frame & (path[:, 2] > target["dist_m"]))
    runs = np.split(hidden, np.flatnonzero(np.diff(hidden) > 1) + 1)
    longest = max(map(len, runs)) / fps
    assert longest <= 1.5, f"fully hidden for {longest:.2f} s across both obstacles"


def test_pass_behind_crosses_the_requested_mask_core():
    scene = _scene()
    target_mask = np.zeros((1080, 1920), dtype=np.uint8)
    target_mask[200:604, 912] = 255
    target = _obstacle(scene, target_mask, [912, 200, 1, 404])
    neighbor_mask = np.zeros_like(target_mask)
    neighbor_mask[200:647, 913:1009] = 255
    _obstacle(scene, neighbor_mask, [913, 200, 96, 447], dist=25)
    camera = Camera.from_scene(scene)
    for seed in range(4):
        try:
            path = plan_path(
                scene, np.random.default_rng(seed), 180, 30, 0.5, 10,
                "pass_behind", target,
            )
        except ValueError:
            continue  # Rejecting an unobservable target crossing is valid.
        u, v, _ = camera.project(path)
        crosses_target = (abs(u - 912) < 0.5) & (v >= 199.5) & (v < 603.5)
        assert crosses_target.any(), f"seed {seed}: nearest center is {abs(u - 912).min():.2f} px away"
        assert np.all(path[crosses_target, 2] > target["dist_m"] + 3)


def test_pass_behind_rejects_too_long_hide_within_two_seconds():
    scene = _scene(horizon=800)
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[30:765, 840:1060] = 255
    obstacle = _obstacle(scene, mask, [840, 30, 220, 735], base_visible=False)

    start = time.perf_counter()
    with pytest.raises(ValueError):
        plan_path(
            scene, np.random.default_rng(0), 300, 30, 0.5, 3,
            "pass_behind", obstacle,
        )
    elapsed = time.perf_counter() - start
    assert elapsed <= 2, f"1920x1080 mask took {elapsed:.3f} s"


def test_pass_behind_rejects_thin_branches_within_two_seconds():
    scene = _scene()
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[220:316, 8:1913:16] = 255
    mask[220, 8:1913] = 255
    # All reachable branches are one pixel wide. At depth <= 250 m
    # the drone is more than 3 pixels wide, so none can fully hide it.
    obstacle = _obstacle(scene, mask, [8, 220, 1905, 96], base_visible=False)

    start = time.perf_counter()
    with pytest.raises(ValueError):
        plan_path(scene, np.random.default_rng(0), 180, 30, 0.5, 10, "pass_behind", obstacle)
    elapsed = time.perf_counter() - start
    assert elapsed <= 2, f"1920x1080 thin-branch mask took {elapsed:.3f} s"


def test_single_row_all_sky_photo_is_transparent():
    photo = np.full((1, 8, 3), (230, 165, 80), dtype=np.uint8)
    alpha = foreground_matte(photo, horizon_frac=None)
    np.testing.assert_array_equal(alpha, np.zeros(photo.shape[:2], dtype=np.float32))


@pytest.mark.parametrize("provide_sky", [False, True], ids=["auto", "explicit"])
def test_tiny_all_sky_photo_is_transparent(provide_sky):
    photo = np.full((4, 8, 3), (230, 165, 80), dtype=np.uint8)
    sky = np.ones(photo.shape[:2], dtype=bool) if provide_sky else None
    alpha = foreground_matte(photo, horizon_frac=None, sky=sky)
    np.testing.assert_array_equal(alpha, np.zeros(photo.shape[:2], dtype=np.float32))


def test_zero_horizon_no_sky_does_not_key_out_foreground():
    photo = np.full((120, 200, 3), (28, 55, 132), dtype=np.uint8)
    alpha = foreground_matte(photo, horizon_frac=0)
    np.testing.assert_array_equal(alpha, np.ones(photo.shape[:2], dtype=np.float32))


def _sky_and_ground(height, width):
    photo = np.empty((height, width, 3), dtype=np.uint8)
    photo[:height // 2] = (230, 165, 80)
    photo[height // 2:] = (25, 70, 45)
    return photo


def test_soft_sky_mask_matches_uint8_and_normalized_float():
    photo = _sky_and_ground(120, 200)
    byte_sky = np.full(photo.shape[:2], 255, dtype=np.uint8)
    byte_sky[60:] = 64
    float_sky = byte_sky.astype(np.float32) / 255

    float_alpha = foreground_matte(photo, sky=float_sky)
    byte_alpha = foreground_matte(photo, sky=byte_sky)
    assert float_alpha[90:].mean() >= 0.99
    assert byte_alpha[90:].mean() >= 0.99


def test_low_confidence_byte_sky_mask_cannot_seed_sky():
    photo = _sky_and_ground(120, 200)
    byte_sky = np.ones(photo.shape[:2], dtype=np.uint8)
    float_sky = byte_sky.astype(np.float32) / 255

    expected = np.ones(photo.shape[:2], dtype=np.float32)
    np.testing.assert_array_equal(foreground_matte(photo, sky=float_sky), expected)
    np.testing.assert_array_equal(foreground_matte(photo, sky=byte_sky), expected)


def test_full_size_matte_finishes_within_two_seconds():
    photo = _sky_and_ground(1080, 1920)
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        alpha = foreground_matte(photo, horizon_frac=0.5)
        durations.append(time.perf_counter() - start)
        assert alpha.shape == (1080, 1920)
    assert statistics.median(durations) <= 2, f"1920x1080 matte timings: {durations}"
