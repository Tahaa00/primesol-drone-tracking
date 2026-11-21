import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth import depth as D  # noqa: E402
from synth import generate as g  # noqa: E402


def _scene_photo(path):
    img = np.zeros((600, 900, 3), np.uint8)
    for y in range(600):                                   # smooth sky gradient above the horizon (row 300)
        img[y] = (235 - y // 6, 215 - y // 8, 190)
    rng = np.random.default_rng(0)
    ground = np.clip(rng.normal(70, 25, (300, 900, 3)), 1, 255).astype(np.uint8)
    img[300:] = ground
    img[120:300, 400:520] = (25, 45, 25)                   # a tree poking above the horizon
    cv2.imwrite(str(path), img)


def test_fallback_depth_sky_far_ground_monotonic(tmp_path):
    p = tmp_path / "forest_zz.jpg"
    _scene_photo(p)
    r = D._depth_fallback(p)
    assert r.dtype == np.float32 and np.isfinite(r).all() and r.min() >= 0 and r.max() <= 1.0
    h, w = r.shape
    sky = r[int(h * 0.05), int(w * 0.1)]
    assert sky == 1.0                                      # sky = farthest
    tree = r[int(h * 0.35), int(w * 0.5)]
    assert tree < 0.99                                     # the tree has its own, nearer depth
    near, far = r[int(h * 0.97), int(w * 0.2)], r[int(h * 0.55), int(w * 0.2)]
    assert near < far < 1.0                                # ground: bottom near, towards the horizon far
    z = D.rel_to_metres(r)
    assert 4.0 < np.min(z) and np.isinf(z).any()
    rows = np.median(r[int(h * 0.52):, :int(w * 0.3)], axis=1)
    assert np.all(np.diff(rows) <= 0.02)                   # monotone-ish down the image


def _crop(border_white=False, fringe=False):
    c = np.zeros((40, 40, 4), np.uint8)
    yy, xx = np.mgrid[:40, :40]
    rr = np.hypot(yy - 19.5, xx - 19.5)
    c[..., :3] = 60
    c[..., 3] = (np.clip((15 - rr) * 255, 0, 255)).astype(np.uint8)
    if fringe:                                             # soft edge with white (contaminated) colour
        edge = (rr > 12) & (rr < 17)
        c[edge, :3] = 255
        c[..., 3] = (np.clip((17 - rr) / 5 * 255, 0, 255)).astype(np.uint8)
    if border_white:
        c[0, :], c[-1, :], c[:, 0], c[:, -1] = (255, 255, 255, 255), (255, 255, 255, 255), (255, 255, 255, 255), (255, 255, 255, 255)
    return c


def _render(crop, cx, cy, z, scene=None, bg=120):
    frame = np.full((g.H, g.W, 3), bg, np.uint8)
    d = SimpleNamespace(flip=False, soft=False, labelled=False)
    c = dict(haze_beta=0.0, camouflage=0.0, motion_blur=0.0)
    meta = dict(bg_ref=[120, 120, 120])
    box = g.render_drone(frame, crop, meta, cx, cy, 40.0, 0.0, (0.0, 0.0), d, c, z, None, np.random.default_rng(1),
                         scene=scene)
    return frame, box


def _block_scene():
    sc = np.zeros((g.H // 2, g.W // 2), np.float32)       # half-res gain map, sky = 0
    gain = (g.Z_NEAR / 10.0) ** g.PhotoBG.SH_GAMMA         # object at 10 m
    sc[100:400, 300:600] = gain                            # block x 600..1200, y 200..800 in output px
    return sc


def test_occlusion_hides_drone_behind_near_block():
    sc = _block_scene()
    _, full = _render(_crop(), 300, 300, 30.0, sc)         # in the open sky, left of the block
    _, hidden = _render(_crop(), 900, 500, 30.0, sc)       # fully behind the 10 m block
    _, front = _render(_crop(), 900, 500, 6.0, sc)         # nearer than the block: visible
    _, edge = _render(_crop(), 600, 500, 30.0, sc)         # half behind the block edge
    assert full is not None and hidden is None and front is not None
    assert edge is not None and edge[2] < 0.75 * full[2]   # box covers only the visible part


def test_no_halo_and_no_pale_rectangle():
    bg = 120
    frame, box = _render(_crop(border_white=True, fringe=True), 500, 500, 30.0, None, bg)
    assert box is not None
    patch = frame[480:520, 480:520].astype(int)
    yy, xx = np.mgrid[:40, :40]
    rr = np.hypot(yy - 19.5, xx - 19.5)
    ring = (rr > 11) & (rr < 20)
    assert patch[ring].max() <= bg + 14                    # nothing brighter than the background (no pale fringe)
    corners = np.concatenate([patch[:2, :2].ravel(), patch[-2:, -2:].ravel()])
    assert np.abs(corners - bg).mean() < 3                 # no rectangle from the crop border


def test_parallax_remap_has_no_holes(tmp_path):
    p = tmp_path / "forest_pp.jpg"
    _scene_photo(p)
    depth = D._depth_fallback(p)
    bg = g.PhotoBG(str(p), 40, np.random.default_rng(2), camera_move=70, depth=depth)
    f0 = bg.get(0)[0]
    moved = 0.0
    for k in range(0, 40, 3):
        f, T = bg.get(k)
        assert cv2.blur(f, (15, 15)).min() > 12       # no black / unfilled areas anywhere
        assert bg.sh_out.min() >= 0 and bg.sh_out.max() <= 1.0001
        moved = max(moved, float(np.abs(f.astype(int) - f0.astype(int)).mean()))
    assert moved > 0.5
