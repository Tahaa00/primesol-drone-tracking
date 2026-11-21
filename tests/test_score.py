import numpy as np

from eval.score import load_txt, score


def make(frames, gid, pid_fn, x0=100, dx=2, y=100, w=40, h=30):
    return [[f, pid_fn(f), x0 + dx * f, y, w, h, 1] for f in frames]


def gt_two(n=100):
    return np.array(make(range(1, n + 1), 1, lambda f: 1) + make(range(1, n + 1), 2, lambda f: 2, y=600), float)


def test_perfect():
    gt = gt_two()
    r = score(gt, gt.copy())
    assert r["f1"] == 1 and r["idf1"] == 1 and r["id_switches"] == 0 and r["mota"] == 1


def test_swapped_ids():
    gt = gt_two()
    pred = gt.copy()
    mid = pred[:, 0] > 50
    pred[mid, 1] = 3 - pred[mid, 1]
    r = score(gt, pred)
    assert r["id_switches"] == 2
    assert r["f1"] == 1 and r["idf1"] < 1


def _gap_case(new_id):
    frames = [f for f in range(1, 101) if not 40 <= f < 60]  # 20-frame gap
    gt = np.array(make(frames, 1, lambda f: 1), float)
    pred = np.array(make(frames, 1, lambda f: 7 if f >= 60 and new_id else 7), float)
    if new_id:
        pred[pred[:, 0] >= 60, 1] = 8
    return gt, pred


def test_gap_recovered_same_id():
    r = score(*_gap_case(False))
    assert len(r["gaps"]) == 1 and r["gaps"][0]["length"] == 20
    assert r["gaps"][0]["recovered"] and r["recovery_rate"] == 1.0
    assert r["recovery_by_gap"]["15-59"] == {"n": 1, "recovered": 1, "rate": 1.0}


def test_gap_not_recovered_new_id():
    r = score(*_gap_case(True))
    assert not r["gaps"][0]["recovered"] and r["recovery_rate"] == 0.0
    assert r["id_switches"] == 1


def test_empty_pred(tmp_path):
    p = tmp_path / "pred.txt"
    p.write_text("")
    pred = load_txt(p)
    assert pred.shape[0] == 0
    r = score(gt_two(10), pred)
    assert r["tp"] == 0 and r["fn"] == 20 and r["f1"] == 0 and r["idf1"] == 0
    assert score(np.zeros((0, 7)), pred)["tp"] == 0


def test_load_txt_ignores_extra_columns(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,10,10,20,20,1,1,1\n2,1,12,10,20,20,1,1,1\n")
    assert load_txt(p).shape == (2, 9)
