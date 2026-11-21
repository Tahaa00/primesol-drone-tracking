"""Bpy-free checks for lens effects and scanline-aligned ground truth."""

import json

import numpy as np
import pytest

from synth3d.labels import Box
from synth3d.post_fx import Lens, Region, _process_job, lens_occlusion, process_frames, rolling_shutter, write_rgb
from synth3d.shot_schema import normalize_shot


def test_lens_is_seeded_and_drifts_slightly():
    rgb = np.random.default_rng(0).integers(0, 256, (100, 140, 3), dtype=np.uint8)
    lens = Lens(12, .9, .8)
    image, opacity = lens.apply(rgb, .5)
    repeat, repeat_opacity = Lens(12, .9, .8).apply(rgb, .5)
    assert np.array_equal(image, repeat)
    assert np.array_equal(opacity, repeat_opacity)
    assert not np.array_equal(image, rgb)
    assert not np.array_equal(image, Lens(13, .9, .8).apply(rgb, .5)[0])
    assert not np.array_equal(image, lens.apply(rgb, 1.5)[0])


def test_zero_intensity_is_identity():
    rgb = np.full((24, 32, 3), 128, dtype=np.uint8)
    image, opacity = Lens(12, 0, 0).apply(rgb, .5)
    assert image is rgb
    assert not opacity.any()


def test_rolling_shutter_zero_velocity_is_identity():
    rgb = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    regions = {1: Region.from_box(Box(1, 3, 5, 4, 6))}
    image, masks = rolling_shutter(rgb, regions, {1: (0, 0)}, .02)
    assert image is rgb
    assert masks is regions


def test_rolling_shutter_shears_a_moving_rectangle():
    rgb = np.zeros((20, 32, 3), dtype=np.uint8)
    rgb[4:9, 3:7] = [255, 0, 0]
    rect = Region.from_box(Box(1, 3, 4, 4, 5))
    image, masks = rolling_shutter(rgb, {1: rect}, {1: (1000, 0)}, .02)
    # The readout is 1 ms per row. Rows 4 through 8 move right 4 through 8 px.
    expected = np.zeros(rgb.shape[:2], dtype=bool)
    for row in range(4, 9):
        expected[row, 3 + row:7 + row] = True
    assert masks[1].box(1) == Box(1, 7, 4, 8, 5)
    assert np.array_equal(image[..., 0] == 255, expected)
    assert np.array_equal(masks[1].pixels, expected[4:9, 7:15])


def test_vertical_motion_uses_output_row_time_and_visible_pixels():
    rgb = np.zeros((16, 30, 3), dtype=np.uint8)
    mask = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 1]], dtype=bool)
    rgb[2:5, 5:8][mask] = [255, 0, 0]
    image, regions = rolling_shutter(rgb, {1: Region(5, 2, mask)}, {1: (-1000, 250)}, .016)
    # Source y = output y - round(output y / 4); source rows 2 and 4
    # land on output rows 2--3 and 5--6. The source hole stays empty.
    y, x = np.nonzero(image[..., 0] == 255)
    assert list(zip(y, x)) == [(2, 3), (3, 2), (5, 1), (5, 2), (6, 0), (6, 1)]
    assert regions[1].box(1) == Box(1, 0, 2, 4, 5)


def test_lens_coverage_counts_opaque_pixels_and_keeps_labels():
    box = Box(3, 0, 0, 2, 2)
    assert lens_occlusion(np.array([[.9, .2], [.8, .79]]), box) == .5
    boxes = {1: [Box(3, 0, 0, 140, 100)]}
    camera = normalize_shot({"camera": {"lens_dirt": 1, "lens_drops": .5}})["camera"]
    rgb = np.full((100, 140, 3), 128, dtype=np.uint8)
    _, result, labels, coverage = next(process_frames(lambda _: rgb, boxes, camera, 12, .04))
    assert labels == boxes[1]
    assert 0 < coverage[3] < 1
    assert not np.array_equal(result, rgb)


def test_sequence_uses_visible_shapes_and_neighboring_positions():
    rgb = np.zeros((20, 32, 3), dtype=np.uint8)
    area = np.array([[0, 1], [1, 1]], dtype=bool)
    boxes = {1: [Box(1, 2, 5, 2, 2)], 2: [Box(1, 10, 5, 2, 2)]}
    regions = {1: {1: Region(2, 5, area)}, 2: {1: Region(10, 5, area)}}
    frames = {1: rgb.copy(), 2: rgb.copy()}
    for n, items in regions.items():
        left = items[1].left
        frames[n][5:7, left:left + 2][area] = [255, 0, 0]
    camera = normalize_shot({"camera": {"rolling_shutter": True, "readout_ms": 40}})["camera"]
    first, last = process_frames(frames.__getitem__, boxes, camera, 12, .02, regions=regions)
    # Row shifts are 4 px and 5 px. Both warped mask rows start at x=7.
    assert first[2] == [Box(1, 7, 5, 2, 2)]
    assert last[2] == [Box(1, 15, 5, 2, 2)]


def test_render_job_uses_saved_masks_for_shifted_ground_truth(tmp_path):
    shape = np.array([[0, 1], [1, 1]], dtype=bool)
    boxes = {}
    for frame, left in enumerate((2, 10), start=1):
        np.savez_compressed(tmp_path / f"{frame:06d}.npz", xy_1=(left, 5), **{"1": shape})
        rgb = np.zeros((20, 32, 3), dtype=np.uint8)
        rgb[5:7, left:left + 2][shape] = 255
        write_rgb(tmp_path / f"{frame:06d}.jpg", rgb)
        boxes[frame] = [vars(Box(1, left, 5, 2, 2))]
    camera = normalize_shot({"camera": {"rolling_shutter": True, "readout_ms": 40}})["camera"]
    job = tmp_path / "post_fx.json"
    job.write_text(json.dumps({"frames": str(tmp_path), "masks": str(tmp_path), "boxes": boxes,
                               "camera": camera, "seed": 12, "step_s": .02}), encoding="utf-8")

    _process_job(job)

    result = json.loads(job.read_text(encoding="utf-8"))
    assert result["boxes"] == {"1": [vars(Box(1, 7, 5, 2, 2))], "2": [vars(Box(1, 15, 5, 2, 2))]}
    assert result["lens_occlusion"] == [{"frame": n, "id": 1, "fraction": 0} for n in (1, 2)]


def test_camera_settings_and_legacy_aliases():
    shot = normalize_shot({"camera": {"lens_drops": .7, "readout_ms": 15},
                           "hazards": {"lens_dirt": .3, "rolling_shutter": True}})
    assert shot["camera"] | {"lens_dirt": .3, "lens_drops": .7,
                             "rolling_shutter": True, "readout_ms": 15} == shot["camera"]
    assert normalize_shot(shot) == shot
    with pytest.raises(ValueError, match="camera.lens_drops"):
        normalize_shot({"camera": {"lens_drops": 2}})
