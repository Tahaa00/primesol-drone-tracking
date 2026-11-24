import json

import numpy as np

from eval import detect_map as dm


def gt_rows(boxes):  # (frame, x, y, w, h)
    return np.array([[f, 1, x, y, w, h, 1, 1, 1] for f, x, y, w, h in boxes], dtype=float)


def pr_rows(boxes):  # (frame, x, y, w, h, conf)
    return np.array([[f, -1, x, y, w, h, c] for f, x, y, w, h, c in boxes], dtype=float)


def test_perfect_predictions():
    gt = gt_rows([(1, 10, 10, 20, 20), (2, 12, 10, 20, 20)])
    pred = pr_rows([(1, 10, 10, 20, 20, 0.9), (2, 12, 10, 20, 20, 0.8)])
    r = dm.evaluate(gt, pred, conf=0.5)
    assert r["map50"] == 1.0 and r["map50_95"] == 1.0
    assert (r["precision"], r["recall"], r["f1"]) == (1.0, 1.0, 1.0)


def test_no_predictions_and_no_gt():
    gt = gt_rows([(1, 0, 0, 10, 10)])
    r = dm.evaluate(gt, np.zeros((0, 7)), conf=0.5)
    assert r["map50"] == 0.0 and r["recall"] == 0.0 and r["fn"] == 1
    r = dm.evaluate(np.zeros((0, 9)), pr_rows([(1, 0, 0, 5, 5, 0.9)]), conf=0.5)
    assert np.isnan(r["map50"]) and r["fp"] == 1


def test_false_positive_ranked_first_lowers_ap():
    gt = gt_rows([(1, 10, 10, 20, 20)])
    # high-confidence miss (other frame has no GT) ranks above the true hit
    pred = pr_rows([(2, 50, 50, 20, 20, 0.9), (1, 10, 10, 20, 20, 0.5)])
    r = dm.evaluate(gt, pred, conf=0.1)
    assert abs(r["map50"] - 0.5) < 1e-9
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 0


def test_conf_threshold_and_duplicate_is_fp():
    gt = gt_rows([(1, 10, 10, 20, 20)])
    pred = pr_rows([(1, 10, 10, 20, 20, 0.9), (1, 11, 10, 20, 20, 0.8), (1, 10, 10, 20, 20, 0.2)])
    r = dm.evaluate(gt, pred, conf=0.5)
    assert (r["tp"], r["fp"], r["n_pred"]) == (1, 1, 2)


def test_map50_95_below_map50_for_shifted_boxes():
    gt = gt_rows([(1, 0, 0, 20, 20)])
    pred = pr_rows([(1, 3, 0, 20, 20, 0.9)])  # IoU = 17/23 = 0.74
    r = dm.evaluate(gt, pred, conf=0.5)
    assert r["map50"] == 1.0
    assert abs(r["map50_95"] - 5 / 10) < 1e-9  # matches thresholds 0.50..0.70 only (5 of 10)


def test_width_bins_and_every():
    gt = gt_rows([(1, 0, 0, 10, 10), (1, 100, 0, 20, 20), (1, 200, 0, 40, 40), (2, 0, 0, 10, 10)])
    pred = pr_rows([(1, 0, 0, 10, 10, 0.9), (1, 200, 0, 40, 40, 0.9), (2, 0, 0, 10, 10, 0.9)])
    r = dm.evaluate_all(gt, pred, conf=0.5)
    assert r["by_width"]["<15"]["recall"] == 1.0 and r["by_width"]["<15"]["n_gt"] == 2
    assert r["by_width"]["15-30"]["recall"] == 0.0 and r["by_width"]["15-30"]["n_gt"] == 1
    assert r["by_width"][">30"]["f1"] == 1.0
    r2 = dm.evaluate_all(gt, pred, conf=0.5, every=2)  # keeps frame 1 only
    assert r2["n_gt"] == 3


def test_cli_writes_json(tmp_path):
    (tmp_path / "gt.txt").write_text("1,1,10,10,20,20,1,1,1\n")
    (tmp_path / "p.txt").write_text("1,3,10,10,20,20,0.9\n")
    out = tmp_path / "m.json"
    dm.main(["--gt", str(tmp_path / "gt.txt"), "--pred", str(tmp_path / "p.txt"), "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["map50"] == 1.0 and set(data["by_width"]) == {"<15", "15-30", ">30"}
    assert data["by_width"]["<15"]["map50"] is None  # no GT in bin -> null, valid JSON


def test_load_boxes_short_rows_raise_clear_errors(tmp_path):
    import pytest
    p = tmp_path / "p.txt"
    p.write_text("1,-1,0,0,10,10\n")  # no confidence column
    with pytest.raises(ValueError, match="7 MOT columns"):
        dm.load_boxes(p, min_cols=7)
    p.write_text("1,-1,0,0,10,10,0.9\n2,-1,0,0,10\n")  # one short row must not truncate the rest
    with pytest.raises(ValueError, match=":2:"):
        dm.load_boxes(p, min_cols=7)
    p.write_text("1,-1,0,0,10,10,0.9\n")
    assert dm.load_boxes(p, min_cols=7).shape == (1, 7)


def test_reuse_dets_only_when_settings_match(tmp_path, monkeypatch):
    import types
    from eval import run_pipeline as rp
    calls = []

    def fake_detect(video, weights, imgsz, conf, device, classes, every, max_frames):
        calls.append(conf)
        return np.zeros((0, 6)), {"n_frames": 1, "last_frame": 1, "ms_per_frame": 1.0}
    monkeypatch.setattr(rp, "detect", fake_detect)
    monkeypatch.setattr(rp, "find_clip", lambda c: ("x", tmp_path / "v.mp4", None))
    a = types.SimpleNamespace(reuse_dets=True, classes="all", weights="w.pt", imgsz=640, conf=0.1, device="cpu",
                              every=1, max_frames=0, max_drones=1, tracker="simple")
    rp.run_clip("c", a, tmp_path)
    rp.run_clip("c", a, tmp_path)
    assert calls == [0.1]  # reused
    a.conf = 0.3
    rp.run_clip("c", a, tmp_path)
    assert calls == [0.1, 0.3]  # settings changed -> recomputed
