import json

import numpy as np

from eval import failure_map
from eval.object_bins import build_rows, load_rows_csv, main, summarize, write_outputs


def gt_pred():
    # id1 small (w=10), id2 big (w=80), 10 frames each. id2 missed in frames 6-10; id1's pred id changes at frame 6.
    gt, pred = [], []
    for f in range(1, 11):
        gt.append([f, 1, 100 + 2 * f, 100, 10, 10, 1])
        gt.append([f, 2, 600, 400, 80, 60, 1])
        pred.append([f, 7 if f < 6 else 8, 100 + 2 * f, 100, 10, 10, 1])
        if f <= 5:
            pred.append([f, 9, 600, 400, 80, 60, 1])
    pred.append([3, 50, 112, 100, 10, 10, 1])  # unmatched box right next to GT 1 (FP-near)
    return np.array(gt, float), np.array(pred, float)


def test_rows_and_bins():
    gt, pred = gt_pred()
    rows = build_rows(gt, pred, frame_size=(1920, 1080), conditions={"weather": "fog", "size_px": 20})
    assert len(rows) == 20
    small = [r for r in rows if r["id"] == 1]
    big = [r for r in rows if r["id"] == 2]
    assert sum(r["matched"] for r in small) == 10 and sum(r["matched"] for r in big) == 5
    assert sum(r["id_switch"] for r in small) == 1 and sum(r["id_switch"] for r in big) == 0
    assert sum(r["fp_near"] for r in small) >= 1
    assert all(r["k_weather"] == "fog" for r in rows)
    assert not any(r["edge"] for r in rows)
    s = summarize(rows)
    assert s["overall"]["recall"] == 15 / 20
    assert s["dims"]["width"]["<15"]["recall"] == 1.0
    assert s["dims"]["width"][">60"]["recall"] == 0.5
    assert s["dims"]["width"][">60"]["id_switches"] == 0
    assert s["dims"]["width"]["<15"]["id_switches"] == 1


def test_edge_and_visibility_flags():
    gt = np.array([[1, 1, 0, 500, 20, 20, 1], [1, 2, 900, 500, 20, 20, 1]], float)
    rows = build_rows(gt, np.zeros((0, 7)), frame_size=(1920, 1080), visibility={(1, 1): 0.3, (1, 2): 1.0})
    assert [r["edge"] for r in rows] == [True, False]
    assert [r["visible_frac"] for r in rows] == [0.3, 1.0]
    assert all(r["matched"] == 0 for r in rows)
    assert summarize(rows)["dims"]["visible_frac"]["<0.5"]["n"] == 1


def test_near_crossing_flag():
    gt = np.array([[1, 1, 100, 100, 20, 20, 1], [1, 2, 130, 100, 20, 20, 1], [1, 3, 900, 900, 20, 20, 1]], float)
    rows = build_rows(gt, np.zeros((0, 7)))
    assert [r["near_crossing"] for r in rows] == [True, True, False]


def test_cli_and_failure_map(tmp_path):
    gt, pred = gt_pred()
    for name, arr in (("gt.txt", gt), ("pred.txt", pred)):
        (tmp_path / name).write_text("\n".join(",".join(str(int(v)) for v in r) for r in arr))
    (tmp_path / "c.json").write_text(json.dumps({"weather": "rain", "size_px": 30}))
    main(["--gt", str(tmp_path / "gt.txt"), "--pred", str(tmp_path / "pred.txt"),
          "--conditions", str(tmp_path / "c.json"), "--out", str(tmp_path / "out")])
    summ = json.loads((tmp_path / "out" / "object_bins_summary.json").read_text())
    assert summ["overall"]["n"] == 20
    assert len(load_rows_csv(tmp_path / "out" / "object_bins.csv")) == 20
    md = failure_map.build(tmp_path / "none", tmp_path / "none", tmp_path / "out" / "object_bins.csv")
    assert "Worst object bins" in md and ">60" in md


def test_write_outputs_empty(tmp_path):
    assert write_outputs([], tmp_path)["overall"]["n"] == 0
