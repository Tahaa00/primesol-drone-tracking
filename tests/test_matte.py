"""Sky / foreground matte on a synthetic photo with known ground truth (no real data needed)."""
import cv2
import numpy as np
import pytest

from synth.matte import foreground_matte

H, W = 540, 960
HORIZON = 0.6


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(0)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img = np.array([225, 150, 70], np.float32) * (1 - y) + np.array([235, 225, 215], np.float32) * y   # steep sky gradient
    img = np.repeat(img, W, 1)
    cv2.circle(img, (700, 90), 45, (250, 250, 250), -1)                      # a cloud ...
    img = cv2.GaussianBlur(img, (0, 0), 12)                                  # ... with soft rims
    gt = np.zeros((H, W), np.uint8)
    cv2.rectangle(gt, (0, 400), (W, H), 255, -1)                             # ground
    cv2.rectangle(gt, (100, 250), (260, 400), 255, -1)                       # building
    cv2.line(gt, (500, 400), (500, 200), 255, 6)                             # trunk
    twig = np.zeros((H, W), np.uint8)
    cv2.line(twig, (500, 260), (600, 200), 255, 2)                           # 2 px twig
    hair = np.zeros((H, W), np.uint8)
    cv2.line(hair, (500, 300), (400, 240), 255, 1, cv2.LINE_AA)              # 1 px twig
    wire = np.zeros((H, W), np.uint8)
    cv2.line(wire, (0, 30), (W, 45), 255, 1, cv2.LINE_AA)                    # floats: hangs on nothing
    obj = np.maximum(np.maximum(gt, twig), hair)
    tex = rng.uniform(20, 70, (H, W, 3)).astype(np.float32)                  # dark, textured objects
    for m in (obj, wire):
        a = (m.astype(np.float32) / 255)[..., None]
        img = img * (1 - a) + tex * a
    img = np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    return dict(img=img, gt=gt > 0, twig=twig > 0, hair=hair > 127, wire=wire > 127,
                matte=foreground_matte(img, HORIZON))


def disc(cx, cy, r=20):
    a = np.zeros((H, W), np.float32)
    cv2.circle(a, (cx, cy), r, 1.0, -1)
    return a


def visible_share(scene, cx, cy):
    """Drone behind the scene: visible alpha = drone alpha * (1 - matte)."""
    a = disc(cx, cy)
    return float((a * (1 - scene["matte"])).sum() / a.sum())


def test_shape_and_range(scene):
    m = scene["matte"]
    assert m.shape == (H, W) and m.dtype == np.float32
    assert 0.0 <= m.min() and m.max() <= 1.0


def test_open_sky_is_zero_despite_gradient_and_cloud(scene):
    far = cv2.dilate((scene["gt"] | scene["twig"] | scene["hair"]).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    assert float(scene["matte"][far].mean()) < 0.005
    assert float(scene["matte"][60:120, 660:740].max()) < 0.05             # the cloud is sky


def test_solid_objects_are_one(scene):
    inner = cv2.erode(scene["gt"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    assert float(scene["matte"][inner].mean()) > 0.99


def test_outline_is_pixel_sharp(scene):
    m, gt = scene["matte"], scene["gt"]
    inter, union = ((m > 0.5) & gt).sum(), ((m > 0.5) | gt).sum()
    assert inter / union > 0.97
    assert float(m[300:380, 270:290].max()) < 0.05                          # sky 10 px beside the building wall


def test_twigs_are_kept_thin_twig_is_partial(scene):
    m = scene["matte"]
    assert float(m[scene["twig"]].mean()) > 0.6
    hair = float(m[scene["hair"]].mean())
    assert 0.15 < hair < 0.98                                               # partial alpha, not gone and not a blob
    near = cv2.dilate(scene["twig"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    near &= cv2.dilate((scene["twig"] | scene["gt"]).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    assert float(m[near].mean()) < 0.02                                     # no halo of "object" around the twig


def test_floating_wire_is_dropped(scene):
    assert float(scene["matte"][scene["wire"]].mean()) < 0.1


def test_partial_occluder_gives_partial_visibility(scene):
    v = visible_share(scene, 550, 230)                                      # drone centred on the 2 px twig
    assert 0.5 < v < 0.97
    v_edge = visible_share(scene, 260, 320)                                 # drone centred on the building's edge
    assert 0.35 < v_edge < 0.65


def test_no_fade_in_open_sky(scene):
    for (cx, cy) in ((800, 250), (350, 120), (700, 90), (330, 330)):       # incl. on the cloud and beside the wall
        assert visible_share(scene, cx, cy) > 0.99


def test_full_hide_only_behind_solid_object(scene):
    assert visible_share(scene, 180, 330) < 0.01                            # behind the building


def test_photo_without_sky_is_solid():
    img = np.random.default_rng(1).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    assert float(foreground_matte(img, 0.5).min()) == 1.0


def test_tiny_all_sky_photo_is_transparent():
    img = np.full((4, 8, 3), (230, 165, 80), np.uint8)                     # too small for a fixed 50 px seed minimum
    assert float(foreground_matte(img).max()) == 0.0
    assert float(foreground_matte(img[:1]).max()) == 0.0                   # a single row
    assert float(foreground_matte(img, sky=np.ones((4, 8), bool)).max()) == 0.0


def test_horizon_at_top_edge_means_no_sky():
    img = np.full((120, 200, 3), (28, 55, 132), np.uint8)                  # smooth wall, would pass as sky
    assert float(foreground_matte(img, 0).min()) == 1.0
    assert float(foreground_matte(img, 0.5).max()) == 0.0                  # same photo with a horizon: all sky


def test_uint8_sky_mask_equals_float_mask(scene):
    sky = np.where(scene["gt"], 64, 255).astype(np.uint8)                   # 64 = "maybe", must not count as sure sky
    sky[cv2.dilate(scene["gt"].astype(np.uint8), np.ones((25, 25), np.uint8)) > 0] = 64
    m8 = foreground_matte(scene["img"], sky=sky)
    mf = foreground_matte(scene["img"], sky=sky.astype(np.float32) / 255)
    assert np.array_equal(m8, mf) and float(m8[450:].mean()) > 0.99
    assert float(foreground_matte(scene["img"], sky=(sky == 255).astype(np.uint8)).min()) == 1.0   # 1/255: not sky


def test_own_sky_mask_is_used(scene):
    sky = ~cv2.dilate(scene["gt"].astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)   # blobby, like depth
    m = foreground_matte(scene["img"], sky=sky)
    assert float(m[scene["twig"]].mean()) > 0.6 and visible_share(dict(matte=m), 800, 250) > 0.99
