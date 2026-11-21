import cv2
import numpy as np

from synth import grade_clips as g


def _scene(halo=False, blur=2.0, seed=0):
    rng = np.random.RandomState(seed)
    img = np.full((120, 120, 3), 150, np.float32)
    a = np.zeros((120, 120), np.float32)
    a[40:80, 40:80] = 1
    a = cv2.GaussianBlur(a, (0, 0), blur)
    drone = np.full((120, 120, 3), 60, np.float32)
    if halo:  # bright ring just outside the drone
        ring = cv2.dilate((a > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) - (a > 0.5).astype(np.uint8)
        img[ring > 0] = 255
    out = img * (1 - a[..., None]) + drone * a[..., None] + rng.normal(0, 2, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _edge(img):
    crop = img[20:100, 20:100]
    return g.edge_features(crop, (20, 20, 40, 40))


def test_halo_scores_lower_clean_edges():
    ref = [_edge(_scene(False, b, s)) for b in (1.5, 2.0, 2.5) for s in range(3)]
    assert all(r is not None for r in ref)
    halo = _edge(_scene(True, 2.0, 9))
    soft = _edge(_scene(False, 2.0, 9))
    refh = [r["halo"] for r in ref]
    assert g.score_vs_ref(halo["halo"], refh, "both", 0.1) < g.score_vs_ref(soft["halo"], refh, "both", 0.1) - 30


def test_calibration_median_is_100():
    ref = np.random.RandomState(1).normal(5, 2, 200)
    assert g.score_vs_ref(float(np.median(ref)), ref) > 99
    assert g.score_vs_ref(float(np.median(ref)) + 10, ref) < 5
    assert g.score_vs_ref(0.0, ref, "high") > 99  # one-sided: low is fine


def _track(jump):
    tr = []
    for f in range(60):
        x = 100 + 2 * f + (300 if jump and f in (20, 40) else 0)
        tr.append((f, x, 100, 30, 30))
    return {1: tr}


def test_jumping_track_scores_lower_flight():
    cam = [(0.0, 0.0)] * 60
    ok_u, ok_t = g.flight_units(_track(False), cam)
    bad_u, bad_t = g.flight_units(_track(True), cam)
    ref = [u["pos"] for u in ok_u]
    s_ok = np.mean([g.score_vs_ref(u["pos"], ref, "high", 1.5) for u in ok_u])
    s_bad = np.mean([g.score_vs_ref(u["pos"], ref, "high", 1.5) for u in bad_u])
    assert bad_t["pos"] >= 4 and ok_t["pos"] == 0
    assert s_bad < s_ok - 20


def test_camera_motion_removed_from_flight():
    tr = {1: [(f, 100 + 25 * f, 100, 30, 30) for f in range(40)]}
    cam = [(0.0, 0.0)] + [(25.0, 0.0)] * 39  # camera pans exactly with the drone
    _, tot = g.flight_units(tr, cam)
    assert tot["pos"] == 0


def test_stress_counts_crossing_and_exit():
    tr = {1: [(f, 10 + 5 * f, 50, 20, 20) for f in range(30)],
          2: [(f, 50, 50, 20, 20) for f in range(10, 20)]}
    st = g.stress_stats(tr, [(1.0, 0.0)] * 30, 30, 30.0, (200, 300), 0.1)
    assert st["crossings"] > 0 and abs(st["shake"] - 1.0) < 1e-6
