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
