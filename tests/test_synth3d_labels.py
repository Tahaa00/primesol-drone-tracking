"""MOT and YOLO labels use only visible silhouette pixels."""

import numpy as np
import pytest

from synth3d.labels import Box, Visibility, silhouette_camera, visibility_summary, visible_box


def test_box_from_visible_pixels_and_formatting():
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[3, 5] = mask[4, 8] = mask[5, 10] = 2
    mask[8, 17] = 1
    box, visibility = visible_box(mask, 2, 5)
    assert visibility == pytest.approx(.60)
    assert box == Box(track_id=2, left=5, top=3, width=6, height=3)
    assert box.mot(1) == "1,2,5,3,6,3,1,1,1"
    assert box.yolo(20, 10) == "0 0.400000 0.450000 0.300000 0.300000"


def test_visibility_combines_occlusion_and_clipping_and_keeps_exactly_30_percent():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[0, :3] = 1
    assert visible_box(mask, 1, 10) == (Box(1, 0, 0, 3, 1), .30)
    box, fraction = visible_box(mask, 1, 11)
    assert box is None
    assert fraction == pytest.approx(3 / 11)


def test_reentry_uses_same_id_and_zero_is_background():
    left = [[3, 0, 0]]
    absent = [[0, 2, 0]]
    right = [[0, 0, 3]]
    assert visible_box(left, 3, 1)[0] == Box(3, 0, 0, 1, 1)
    assert visible_box(absent, 3, 1) == (None, 0)
    assert visible_box(right, 3, 1)[0] == Box(3, 2, 0, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        visible_box(right, 0, 1)


def test_no_silhouette_and_subpixel_coverage():
    assert visible_box([[1]], 1, 0) == (None, 0.0)
    assert visible_box([[1]], 1, 1) == (Box(1, 0, 0, 1, 1), 1.0)


def test_silhouette_crop_preserves_pixel_scale_at_the_frame_edge():
    left, top, width, height = -15, 150, 40, 30
    lens, shift_x, shift_y = silhouette_camera(32, 640, 360, (left, top, width, height))
    focal = 32 * 640 / 36
    cropped_focal = lens * width / 36
    # Project two rays at the left edge of the original image.
    for x in (-.57, -.53):
        y = .003
        orig_x, orig_y = 320 + x * focal, 180 - y * focal
        crop_x = width / 2 - shift_x * width + x * cropped_focal
        crop_y = height / 2 + shift_y * width - y * cropped_focal
        assert (crop_x + left, crop_y + top) == pytest.approx((orig_x, orig_y))


def test_internal_mask_indices_preserve_output_track_ids():
    box, fraction = visible_box([[8, 4, 8]], 8, 3, output_id=101)
    assert box == Box(101, 0, 0, 3, 1)
    assert fraction == pytest.approx(2 / 3)


def test_visibility_statistics_and_hidden_intervals_use_measured_occluder():
    rows = [Visibility(1, 1, .9, 1),
            Visibility(2, 1, 0, 1, "house_2"),
            Visibility(3, 1, 0, 1, "house_2"),
            Visibility(4, 1, 0, 1, "tree_1"),
            Visibility(5, 1, 0, 0, "tree_1"),
            Visibility(6, 1, .29, 1, "tree_1"),
            Visibility(7, 1, .30, .9),
            Visibility(3, 7, 0, 1, "drone_1")]
    stats, intervals = visibility_summary(reversed(rows))
    assert stats["1"] == {"min": 0, "mean": pytest.approx(1.49 / 7), "frames_under_0.3": 5}
    assert stats["7"] == {"min": 0, "mean": 0, "frames_under_0.3": 1}
    assert intervals == [
        {"id": 1, "start_frame": 2, "end_frame": 3, "occluder": "house_2"},
        {"id": 7, "start_frame": 3, "end_frame": 3, "occluder": "drone_1"},
        {"id": 1, "start_frame": 4, "end_frame": 4, "occluder": "tree_1"},
    ]
