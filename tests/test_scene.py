import cv2
import numpy as np
import pytest

from synth.generate import F_PX, H, W
from synth.scene import build_scene, hint_overrides, load_hints


HORIZON = 0.4
BASE = 560


def _scene(tmp_path, split=False, hint=None, horizon=HORIZON):
    photos = tmp_path / "bg_photo"
    depths = tmp_path / "bg_photo_depth"
    photos.mkdir(parents=True)
    depths.mkdir(parents=True)
    photo = photos / "forest_01.jpg"
    bgr = np.full((H, W, 3), (235, 193, 133), dtype=np.uint8)
    depth = np.zeros((H, W), dtype=np.uint16)
    bgr[BASE + 1:] = (75, 140, 108)
    depth[BASE + 1:] = 50000
    bgr[240:BASE + 1, 580:1000] = (40, 86, 37)
    depth[240:BASE + 1, 580:1000] = 24000
    if split:
        bgr[240:BASE + 1, 1000:1330] = (45, 93, 42)
        depth[240:BASE + 1, 1000:1330] = 37000
    assert cv2.imwrite(str(photo), bgr)
    assert cv2.imwrite(str(depths / "forest_01.png"), depth)
    output = tmp_path / "bg_photo_scene"
    return build_scene(photo, tmp_path, horizon=horizon, hints={"forest_01": hint} if hint else {}), output


def test_tree_distance_at_visible_base(tmp_path):
    scene, _ = _scene(tmp_path)
    tree, = [o for o in scene["obstacles"] if o["type"] == "tree"]
    expected = 1.6 * F_PX / (BASE - HORIZON * H)
    assert tree["dist_m"] == pytest.approx(expected, rel=0.10)
    assert tree["base_y"] == pytest.approx(BASE, abs=4)
    assert tree["estimated"] is False
    assert tree["width_m"] == pytest.approx(tree["bbox"][2] * tree["dist_m"] / F_PX)


def test_touching_trees_split_at_depth_jump(tmp_path):
    scene, output = _scene(tmp_path, split=True)
    trees = [o for o in scene["obstacles"] if o["type"] == "tree"]
    assert len(trees) == 2
    masks = [cv2.imread(str(output / o["mask"]), cv2.IMREAD_GRAYSCALE) for o in trees]
    assert all(mask.shape == (H, W) for mask in masks)
    owners = {tuple(mask[400, [800, 1150]] >= 250) for mask in masks}
    assert owners == {(True, False), (False, True)}


def test_sky_mask_and_dist_map(tmp_path):
    scene, output = _scene(tmp_path)
    sky = cv2.imread(str(output / scene["sky_mask"]), cv2.IMREAD_UNCHANGED)
    assert sky.shape == (H, W)
    assert sky.dtype == np.uint8
    assert np.all(sky[:220] == 255)
    assert sky[400, 800] == sky[850, 800] == 0
    depth = np.load(output / scene["dist_map"])
    assert depth.shape == (H // 2, W // 2) and depth.dtype == np.float16
    assert np.isinf(depth[60, 400])
    assert np.isfinite(depth[200, 400])
    assert depth[450, 400] < depth[350, 400]



def test_hint_overrides_parse_both_key_spellings():
    assert hint_overrides({"suggested_horizon_frac": 0.78}) == (0.78, 1.6, True)
    assert hint_overrides({"horizon_frac_suggest": 0.49, "camera_height_m": 100}) == (0.49, 100.0, True)
    assert hint_overrides({"obstacles": []})[2] is False
    assert hint_overrides(None) == (None, 1.6, True)


def test_real_hints_cover_all_categories():
    hints = load_hints()
    assert hints["sunset_09"]["suggested_horizon_frac"] == 0.38
    assert hints["overcast_07"]["obstacles"] == []
    assert {k.rsplit("_", 1)[0] for k in hints} >= {"city", "forest", "mountains", "sunset", "snow", "overcast"}


def test_camera_height_hint_scales_distance(tmp_path):
    low, _ = _scene(tmp_path / "a")
    high, _ = _scene(tmp_path / "b", hint={"camera_height_m": 8.0, "obstacles": [{"type": "tree", "approx_dist_m": [1, 3000]}]})
    assert high["camera"]["h_cam"] == 8.0
    tree = lambda sc: [o for o in sc["obstacles"] if o["type"] == "tree"][0]["dist_m"]
    assert tree(high) == pytest.approx(5 * tree(low), rel=0.01)


def test_very_high_camera_gives_estimated_not_ground_anchored(tmp_path):
    scene, _ = _scene(tmp_path, hint={"camera_height_m": 1800, "obstacles": [{"type": "tree", "approx_dist_m": [1, 3000]}]})
    assert scene["camera"]["h_cam"] == 1800
    assert all(o["estimated"] for o in scene["obstacles"] if o["type"] != "ground")


def test_suggested_horizon_beats_curated_one(tmp_path):
    scene, _ = _scene(tmp_path, hint={"suggested_horizon_frac": 0.3, "obstacles": [{"type": "tree", "approx_dist_m": [1, 3000]}]}, horizon=None)
    assert scene["camera"]["horizon_y"] == pytest.approx(0.3 * H)
    assert scene["horizon_source"] == "hint"


def test_no_obstacle_hint_flags_scene_unusable(tmp_path):
    scene, _ = _scene(tmp_path, hint={"obstacles": []})
    assert scene["usable"] is False
    ok, _ = _scene(tmp_path / "c")
    assert ok["usable"] is True


def test_priors_fix_far_hill_typed_ground(tmp_path):
    hint = {"obstacles": [{"type": "tree", "approx_dist_m": [1, 3000]}], "camera_height_m": 1800}
    scene, _ = _scene(tmp_path, hint=hint)
    assert all(o["type"] != "ground" for o in scene["obstacles"])


@pytest.mark.parametrize("horizon_frac,h_cam", [(0.38, 1.6), (0.76, 1.6), (0.2, 30.0), (0.5, 1.6)])
def test_ground_distance_roundtrips_through_path3d(horizon_frac, h_cam):
    from synth.path3d import Camera
    from synth.scene import _ground_distance
    import math
    horizon = horizon_frac * H
    pitch = math.atan((H / 2 - horizon) / F_PX)
    cam = Camera.from_scene({"camera": dict(f_px=F_PX, cx=W // 2, cy=H // 2, h_cam=h_cam,
                                            horizon_y=horizon, pitch_deg=math.degrees(pitch))})
    for row in (horizon + 30, horizon + 200, H - 5):
        z = float(_ground_distance(np.array([row]), horizon, pitch, h_cam)[0])
        point = np.array([0.0, -h_cam, z])  # level world frame, ground point straight ahead
        v = float(np.ravel(cam.project(point)[1])[0])
        assert v == pytest.approx(row, abs=1.0)


def test_dist_m_matches_dist_map_median(tmp_path):
    scene, output = _scene(tmp_path, split=True)
    depth = np.load(output / scene["dist_map"]).astype(np.float32)
    for o in scene["obstacles"]:
        if o["type"] == "ground":
            continue
        mask = cv2.resize(cv2.imread(str(output / o["mask"]), cv2.IMREAD_GRAYSCALE), (W // 2, H // 2),
                          interpolation=cv2.INTER_AREA) >= 128
        values = depth[mask]
        values = values[np.isfinite(values)]
        assert abs(np.median(values) - o["dist_m"]) / o["dist_m"] <= 0.30


def test_depth_layers_split_near_and_far_part_of_one_region():
    from synth.scene import _depth_layers
    labels = np.zeros((H // 2, W // 2), np.int32)
    labels[50:300, 100:800] = 1
    metres = np.full(labels.shape, np.inf, np.float32)
    metres[50:300, 100:400] = 20.0
    metres[50:300, 400:800] = 400.0
    out = _depth_layers(labels, metres)
    assert out[100, 200] != out[100, 600] and out[100, 200] > 0 and out[100, 600] > 0
    assert _depth_layers(labels, np.where(labels > 0, 20.0, np.inf).astype(np.float32)) is labels
