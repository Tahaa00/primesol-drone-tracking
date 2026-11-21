import csv
import json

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


# ---- review fixes -----------------------------------------------------------
def _fake(seed, shift=0.0, sizes=0.04, conf=0.6, bg_det=0.0, n=12):
    """Minimal analysis dict as analyze_clip returns it (random descriptors)."""
    rng = np.random.RandomState(seed)
    descs = [(rng.rand(225) + shift, rng.rand(6) + shift, rng.rand(8) + shift) for _ in range(n)]
    return {"descs": descs, "edges": [], "lights": [], "flow": [], "flight_units": [],
            "flight_tot": {"pos": 0, "size": 0, "acc": 0, "pairs": 0}, "drop_units": [], "drop_n": 0,
            "rel_sizes": list(sizes * (1 + 0.2 * rng.rand(50))), "border": 0.0,
            "det": {"recall": 1.0, "mean_conf": conf, "fp_per_frame": bg_det, "bg_det_per_frame": bg_det}}


def test_left_out_real_clip_does_not_shape_its_own_reference():
    real = {"a": _fake(1), "b": _fake(2), "c": _fake(3)}
    query = _fake(3)
    s1 = g.grade_clip(query, real, exclude="c")[0]["looks_real"]
    real["c"] = _fake(4, shift=50.0)  # only the left-out clip changes
    s2 = g.grade_clip(query, real, exclude="c")[0]["looks_real"]
    assert abs(s1 - s2) < 1e-9


def test_too_large_drones_lower_looks_real_small_ones_do_not():
    real = {"a": _fake(1), "b": _fake(2), "c": _fake(3)}
    same, why_same, _ = g.grade_clip(_fake(5), real)
    big, why_big, raw = g.grade_clip(_fake(5, sizes=0.10), real)
    small, _, _ = g.grade_clip(_fake(5, sizes=0.01), real)
    assert big["looks_real"] < same["looks_real"] - 20
    assert small["looks_real"] >= same["looks_real"] > 0.8 * small["looks_real"]
    assert "bigger" in why_big["looks_real"] and "bigger" not in why_same["looks_real"]
    assert raw["size_pct"] > 2 * raw["size_pct_real"]


def test_difficulty_centre_comes_from_real_confidence():
    real = {"a": _fake(1, conf=0.8), "b": _fake(2, conf=0.8), "c": _fake(3, conf=0.9)}
    like_real = g.grade_clip(_fake(5, conf=0.8), real)[0]["difficulty"]
    mid = g.grade_clip(_fake(5, conf=0.5), real)[0]["difficulty"]
    assert like_real > 99 and mid < 60
    # a real clip is scored against the OTHER real clips only
    sc, why, raw = g.grade_clip(real["c"], real, exclude="c")
    assert abs(raw["conf_real"] - 0.8) < 1e-9 and "easier" in why["difficulty"]


def test_background_score_catches_unlabelled_detections_and_black_border():
    real = {"a": _fake(1), "b": _fake(2, bg_det=0.1), "c": _fake(3)}
    ok = g.grade_clip(_fake(5), real)[0]["background"]
    bad, why, _ = g.grade_clip(_fake(5, bg_det=6.0), real)
    assert ok > 99 and bad["background"] < 5 and "background" in why["background"]
    bordered = _fake(5)
    bordered["border"] = 0.25  # one black side
    sc, why, _ = g.grade_clip(bordered, real)
    assert sc["background"] == 0 and "black border" in why["background"]
    assert g.grade_clip(_fake(5), real, use_det=False)[0]["background"] == 100  # no weights: border only

    frame = np.full((180, 320), 120, np.float32)
    assert g.border_black_share(frame) == 0
    frame[:, :2] = 0
    assert g.border_black_share(frame) > 0.15
    assert g.border_black_share(np.zeros((180, 320), np.float32)) == 0  # dark scene is not a border


def test_small_helpers():
    assert g.csv_value(float("nan")) == "" and g.csv_value(1.23456) == 1.235 and g.csv_value("x") == "x"
    assert g.find_real_clips("no_such_folder_xyz") == []
    assert g.pick_device("cpu") == "cpu"


def _write_clip(folder, noise, n=24, ids=(1,)):
    folder.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(folder / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    if not vw.isOpened():
        return False
    rng = np.random.RandomState(0)
    rows = []
    for f in range(n):
        img = (rng.randint(0, 255, (240, 320, 3)) if noise else np.full((240, 320, 3), 170)).astype(np.uint8)
        for i in ids:
            x, y = 40 + 4 * f, 40 + 50 * i
            img[y:y + 24, x:x + 30] = 40
            rows.append("%d,%d,%d,%d,30,24,1,1,1" % (f + 1, i, x, y))
        vw.write(img)
    vw.release()
    (folder / "gt.txt").write_text(chr(10).join(rows))
    return True


def test_untrusted_camera_shift_is_ignored(tmp_path, monkeypatch):
    import pytest
    if not _write_clip(tmp_path / "c", noise=True):
        pytest.skip("no mp4 writer")
    worst = lambda a: max(abs(v) for c in a["cam"] for v in c)
    # every frame is fresh noise: phase correlation returns random 30-60 px shifts with a weak peak
    monkeypatch.setattr(g, "MIN_CAM_RESP", -1.0)
    assert worst(g.analyze_clip(tmp_path / "c" / "clip.mp4", tmp_path / "c" / "gt.txt")) > 30
    monkeypatch.undo()
    assert worst(g.analyze_clip(tmp_path / "c" / "clip.mp4", tmp_path / "c" / "gt.txt")) < 15


def test_main_runs_on_short_single_id_clips_without_nan_text(tmp_path):
    import pytest
    run = tmp_path / "run"
    if not _write_clip(run / "clips" / "s0", noise=False, n=8):
        pytest.skip("no mp4 writer")
    real = tmp_path / "real" / "r0"
    _write_clip(real, noise=False, n=30)
    (real / "gt").mkdir()
    (real / "clip.mp4").rename(real / "video.mp4")
    (real / "gt.txt").rename(real / "gt" / "gt.txt")
    out = tmp_path / "grades"
    assert g.main([str(run), "--real", str(tmp_path / "real"), "--out", str(out)]) == 0
    text = (out / "grades.csv").read_text(encoding="utf-8")
    assert len(text.splitlines()) == 3 and "nan" not in text.lower()
    assert (out / "report.html").is_file()


def _scene_grade(tmp_path, conditions, track):
    video = tmp_path / "clip.mp4"
    (tmp_path / "conditions.json").write_text(json.dumps(conditions), encoding="utf-8")
    analysis = _fake(1)
    analysis["scene"] = g.scene_metrics(g.read_conditions(video), {1: track}, 30, 10, (1080, 1920))
    return g.grade_clip(analysis, {"real": _fake(2)})


def test_occlusion_combines_metadata_and_penalizes_each_failure(tmp_path):
    def grade(end=8, occluder=4, partial=0.5):
        conditions = {"drones": {"1": {
            "hidden_intervals": [{"from_frame": 4, "to_frame": end, "occluder_id": occluder}],
            "visibility": [partial, 0.2, 0.8, 0.0],
        }}}
        track = [(2, 100, 100, 20, 20), (end, 100, 100, 20, 20)]
        return _scene_grade(tmp_path, conditions, track)

    good, why, raw = grade()
    assert good["occlusion_realism"] == 100
    assert raw["partial_share"] == 3 / 8  # Frame 4 is in both sources.
    assert raw["full_hidden_s"] == 0.5
    assert "38%" in why["occlusion_realism"]
    assert grade(partial=1.0)[0]["occlusion_realism"] < 100
    long, _, raw = grade(end=19)
    assert raw["full_hidden_s"] == 1.6 and long["occlusion_realism"] < 100
    unlisted, _, raw = grade(occluder=None)
    assert raw["unexplained_hidden_frames"] == 5 and unlisted["occlusion_realism"] < 100


def test_visibility_only_catches_interior_gap_and_excludes_offscreen_frame(tmp_path):
    conditions = {"drones": [{"id": 1, "visibility": [
        1, {"visible_fraction": 0.0, "occluder_id": 4}, 0.2,
        {"visible_fraction": 0.0, "in_frame": False}, 1,
    ]}]}
    track = [(0, 100, 100, 20, 20), (4, 100, 100, 20, 20)]
    sc, _, raw = _scene_grade(tmp_path, conditions, track)
    assert raw["partial_share"] == 0.5
    assert raw["full_hidden_s"] == 0.1
    assert raw["unexplained_hidden_frames"] == 1  # Partial frame below the label threshold.
    assert sc["occlusion_realism"] < 100


def test_hidden_intervals_work_without_a_visibility_log(tmp_path):
    conditions = {"drones": {"1": {"hidden_intervals": [
        {"from_frame": 2, "to_frame": 8, "occluder_id": 3},
        {"from_frame": 9, "to_frame": 16, "occluder_id": 4},
    ]}}}
    track = [(0, 100, 100, 20, 20), (16, 100, 100, 20, 20)]
    scores, _, raw = _scene_grade(tmp_path, conditions, track)
    assert raw["full_hidden_s"] == 1.5
    assert raw["unexplained_hidden_frames"] == 0
    assert raw["partial_share"] == 0
    assert np.isclose(scores["occlusion_realism"], 200 / 3)


def test_projection_uses_median_relative_error_and_matching_depth(tmp_path):
    conditions = {"drones": {"1": {"wingspan_m": 0.5, "z_m": [25, 50, 100, 25, None],
                                   "visibility": [1, 1, 1, 0.5]}}}
    expected = [1663 * 0.5 / z for z in (25, 50, 100)]

    def grade(scale):
        widths = [expected[0] * scale, expected[1] * scale, expected[2] * 2, 2, 2]
        return _scene_grade(tmp_path, conditions, [(f, 100, 100, w, 10) for f, w in enumerate(widths)])

    scores, why, raw = grade(1.1)
    assert scores["projection_consistency"] == 100
    assert np.isclose(raw["projection_error"], 0.10)
    assert "10.0%" in why["projection_consistency"]
    assert np.isclose(grade(0.6)[0]["projection_consistency"], 25)


def test_legacy_conditions_keep_scene_scores_blank_and_training_weights_unchanged(tmp_path):
    scores, why, _ = _scene_grade(tmp_path, {"hidden_runs": [{"id": 1, "from_frame": 1, "to_frame": 8}]}, [])
    for key in g.SCENE_SUBS:
        assert g.csv_value(scores[key]) == ""
        assert key not in why
    old_weights = {k: v for k, v in g.TRAIN_W.items() if k != "occlusion_realism"}
    assert g.weighted(scores, g.TRAIN_W) == g.weighted(scores, old_weights)
    assert np.isclose(g.weighted({"background": 100, "occlusion_realism": 0}, g.TRAIN_W), 50)


def test_main_reports_scene_scores_and_reasons(tmp_path):
    import pytest

    run = tmp_path / "run"
    scene = run / "clips" / "scene"
    if not _write_clip(scene, noise=False, n=8):
        pytest.skip("no mp4 writer")
    visibility = [1.0] * 8
    visibility[3:6] = [0.8, {"visible_fraction": 0, "occluder_id": 1}, 0.8]
    (scene / "conditions.json").write_text(json.dumps({"drones": {"1": {
        "visibility": visibility, "wingspan_m": 0.5, "z_m": [1663 * (320 / 1920) * 0.5 / 30] * 8,
    }}}), encoding="utf-8")
    real = tmp_path / "real"
    _write_clip(real, noise=False, n=8)
    (real / "gt").mkdir()
    (real / "clip.mp4").rename(real / "video.mp4")
    (real / "gt.txt").rename(real / "gt" / "gt.txt")
    out = tmp_path / "grades"
    assert g.main([str(run), "--real", str(real), "--out", str(out)]) == 0
    with (out / "grades.csv").open(encoding="utf-8", newline="") as fh:
        real_row, scene_row = csv.DictReader(fh)
    report = (out / "report.html").read_text(encoding="utf-8")
    for key in g.SCENE_SUBS:
        assert real_row[key] == ""
        assert float(scene_row[key]) == 100
        assert scene_row[f"{key}_reason"] in report
