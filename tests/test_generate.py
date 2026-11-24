"""Generator tests on tiny fake assets (no real data needed)."""
import json

import cv2
import numpy as np
import pytest

from synth import generate as g


@pytest.fixture()
def assets(tmp_path):
    root = tmp_path / "assets"
    for d in ("crops", "bg_video", "bg_still"):
        (root / d).mkdir(parents=True)
    crop = np.zeros((20, 40, 4), np.uint8)
    cv2.ellipse(crop, (20, 10), (16, 6), 0, 0, 360, (30, 30, 30, 255), -1)
    cv2.imwrite(str(root / "crops" / "c.png"), crop)
    json.dump([dict(file="c.png", source="test", w=40, h=20, tone="dark", contrast=0.8, bg_ref=[200, 190, 180],
                    sharpness=50.0, fill=0.4, bg_noise=3.0)], open(root / "crops.json", "w"))
    sky = np.full((540, 960, 3), (210, 200, 190), np.uint8)
    sky[400:] = (40, 80, 40)  # "trees" at the bottom
    cv2.imwrite(str(root / "bg_still" / "s.jpg"), sky)
    return root


def test_focal_length_60deg():
    assert abs(g.F_PX - 1662.8) < 1.0


def test_sample_conditions_ranges():
    rng = np.random.default_rng(0)
    p = g.load_preset("n_drones")
    for _ in range(50):
        c = g.sample_conditions(p, rng)
        assert 1 <= c["n_drones"] <= 10
        assert p["size_px"][0] <= c["size_px"] <= p["size_px"][1]


def test_presets_load():
    for name in ("fara_like", "stress", "n_drones"):
        assert "n_drones" in g.load_preset(name)


def test_make_clip_writes_gt_and_yolo(assets, tmp_path):
    out = tmp_path / "out"
    (out / "yolo" / "images").mkdir(parents=True)
    (out / "yolo" / "labels").mkdir(parents=True)
    preset = g.load_preset("stress")
    job = dict(assets=str(assets), out=str(out), preset=preset, seed=3, name="t0",
               overrides=dict(seconds=1.0, n_drones=3, background="still", exit_rate_per_min=0.0, size_px=60.0),
               yolo_every=10, yolo_class=0)
    c = g.make_clip(job)
    assert c["n_frames"] == 30 and c["n_drones"] == 3
    rows = np.loadtxt(out / "clips" / "t0" / "gt.txt", delimiter=",", ndmin=2)
    assert len(rows) > 0
    assert set(np.unique(rows[:, 1]).astype(int)) <= {1, 2, 3}
    assert rows[:, 0].min() >= 1 and rows[:, 0].max() <= 30
    assert (rows[:, 2] >= 0).all() and (rows[:, 2] + rows[:, 4] <= g.W + 0.5).all()
    assert len(list((out / "yolo" / "labels").glob("*.txt"))) == 3
    cap = cv2.VideoCapture(str(out / "clips" / "t0" / "clip.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    assert json.load(open(out / "clips" / "t0" / "conditions.json"))["gt_rows"] == len(rows)


def test_drone_exit_and_return_same_id(assets):
    rng = np.random.default_rng(1)
    c = dict(speed_mps=10.0, fps=30, exit_seconds_min=1.0, exit_seconds_max=1.0)
    d = g.Drone(1, c, {}, rng, (5.0, 20.0))
    d.start_exit()
    seen_out = False
    for k in range(30 * 12):
        d.step(1 / 30, k)
        if d.mode == "out":
            seen_out = True
        if seen_out and d.mode == "in":
            u, v, s = d.project()
            break
    assert seen_out and d.mode == "in" and d.id == 1


# ---------------------------------------------------------------- new features
def test_set_parsing():
    assert g.parse_overrides(["n_drones=3"]) == {"n_drones": 3}
    assert g.parse_overrides(["n_drones=[3,3]"]) == {"n_drones": [3, 3]}
    assert g.parse_overrides(["photo_category=mountain"]) == {"photo_category": ["mountain"]}
    for bad in ("n_drones=abc", "n_drones=[1,2,3]", "nope=1", "n_drones", "background=sky"):
        with pytest.raises(ValueError):
            g.parse_overrides([bad])
    rng = np.random.default_rng(0)
    p = g.load_preset("fara_like")
    assert g.sample_conditions(p, rng, g.parse_overrides(["n_drones=[3,3]"]))["n_drones"] == 3
    assert g.sample_conditions(p, rng, g.parse_overrides(["n_drones=4", "shake_px=[2,3]"]))["n_drones"] == 4


def test_new_presets_load():
    rng = np.random.default_rng(0)
    for name in ("moving_camera", "demo", "fara_like"):
        c = g.sample_conditions(g.load_preset(name), rng)
        assert c["drift_px"] >= 0 and c["background"] in g.BG_KINDS


def test_shake_within_cover():
    rng = np.random.default_rng(2)
    tr = g.shake_track(300, 12, rng, 30, 60, 2, 3, 250)
    tr, z = g.fit_shake(tr)
    assert 1.03 <= z <= 1.25 + 1e-6
    assert np.abs(tr[:, 2]).max() <= 2 + 12 * 0.04 * 4
    white = np.full((g.H, g.W, 3), 255, np.uint8)
    for dx, dy, da in tr[::10]:
        S = cv2.getRotationMatrix2D((g.W / 2, g.H / 2), da, z)
        S[:, 2] += (dx, dy)
        out = cv2.warpAffine(white, S, (g.W, g.H), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        assert out.min() > 0


def test_photo_bg_no_black_borders(tmp_path):
    img = np.full((600, 900, 3), (220, 200, 180), np.uint8)
    img[300:] = (60, 90, 60)
    rng = np.random.default_rng(5)
    img[300:] = np.clip(img[300:].astype(int) + rng.integers(-40, 40, (300, 900, 3)), 1, 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "p.jpg"), img)
    bg = g.PhotoBG(str(tmp_path / "p.jpg"), 60, np.random.default_rng(1), camera_move=150)
    t0 = None
    for k in range(60):
        f, T = bg.get(k)
        assert f.shape == (g.H, g.W, 3)
        assert min(f[:4].mean(), f[-4:].mean(), f[:, :4].mean(), f[:, -4:].mean()) > 25   # no black border
        assert T.shape == (3, 3)
        if k == 0:
            assert np.allclose(T, np.eye(3), atol=1e-6)
            t0 = f
    assert np.abs(f.astype(int) - t0.astype(int)).mean() > 1     # camera really moved


def test_depth_change_widens_boxes():
    def width_range(depth):
        rng = np.random.default_rng(4)
        c = dict(speed_mps=10.0, fps=30, exit_seconds_min=1.0, exit_seconds_max=1.0, depth_change=depth)
        d = g.Drone(1, c, {}, rng, (4.0, 40.0))
        w = []
        for k in range(30 * 20):
            d.step(1 / 30, k)
            w.append(d.project()[2])
        return max(w) / min(w)
    assert width_range(0.0) < 1.5
    assert width_range(1.0) > 2 * width_range(0.0)


def _drone_crop(w=80, h=40):
    crop = np.zeros((h, w, 4), np.uint8)
    crop[..., :3] = (200, 190, 180)                               # old sky under the transparent part
    cv2.ellipse(crop, (w // 2, h // 2), (w // 2 - 8, h // 4), 0, 0, 360, (30, 30, 30, 255), -1)
    return crop


def test_matte_quality_rejects_junk_cutouts():
    ref = [200, 190, 180]
    clean = _drone_crop()
    assert g.matte_ok(g.matte_quality(clean, ref))
    speck = clean.copy()                                          # speckled matte: many loose opaque crumbs
    rng = np.random.default_rng(0)
    for x, y in zip(rng.integers(1, 79, 60), rng.integers(1, 39, 60)):
        speck[y, x] = (90, 60, 40, 255)
    q = g.matte_quality(speck, ref)
    assert q["specks"] > g.MATTE_LIMITS["specks_max"] and not g.matte_ok(q)
    pale = clean.copy()                                           # opaque patch of the old pale background
    pale[10:30, 20:60] = (200, 190, 180, 255)
    assert not g.matte_ok(g.matte_quality(pale, ref))
    green = clean.copy()                                          # green rim
    ring = cv2.dilate(clean[..., 3], np.ones((7, 7), np.uint8)) - clean[..., 3]
    green[ring > 0] = (40, 160, 40, 255)
    assert not g.matte_ok(g.matte_quality(green, ref))
    box = clean.copy()                                            # filled rectangle
    box[2:-2, 2:-2] = (30, 30, 30, 255)
    assert not g.matte_ok(g.matte_quality(box, ref))


def test_assets_drop_junk_cutouts_and_cache(assets):
    junk = _drone_crop()
    junk[2:-2, 2:-2] = (30, 30, 30, 255)
    cv2.imwrite(str(assets / "crops" / "junk.png"), junk)
    cv2.imwrite(str(assets / "crops" / "good.png"), _drone_crop())
    meta = json.load(open(assets / "crops.json"))
    base = dict(source="test", w=80, h=40, tone="dark", contrast=0.8, bg_ref=[200, 190, 180], sharpness=50.0,
                fill=0.4, bg_noise=3.0)
    meta += [dict(base, file="junk.png"), dict(base, file="good.png")]
    json.dump(meta, open(assets / "crops.json", "w"))
    for _ in range(2):                                            # second pass reads the cache
        a = g.Assets(str(assets))
        assert sorted(m["file"] for m in a.crops["dark"]) == ["c.png", "good.png"]
        assert a.matte_rejected == {"test": 1}
    assert (assets / ".crop_quality_cache.json").exists()



def test_still_background_falls_back_to_video_when_no_stills(assets, tmp_path):
    """Assets with only bg_video (no bg_still) must not crash when the preset picks a still background."""
    for f in (assets / "bg_still").glob("*"):
        f.unlink()
    wr = cv2.VideoWriter(str(assets / "bg_video" / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for i in range(40):
        fr = np.full((540, 960, 3), (210, 200, 190), np.uint8)
        fr[400:] = (40, 80, 40)
        wr.write(fr)
    wr.release()
    json.dump(dict(name="v", fps=30.0, n_frames=40, motion=[np.eye(2, 3).tolist()] * 40),
              open(assets / "bg_video" / "v.json", "w"))
    out = tmp_path / "out"
    (out / "yolo" / "images").mkdir(parents=True)
    (out / "yolo" / "labels").mkdir(parents=True)
    job = dict(assets=str(assets), out=str(out), preset=g.load_preset("stress"), seed=3, name="t1",
               overrides=dict(seconds=1.0, n_drones=1, background="still", exit_rate_per_min=0.0, size_px=60.0),
               yolo_every=10, yolo_class=0)
    c = g.make_clip(job)
    assert c["background"] == "video"
