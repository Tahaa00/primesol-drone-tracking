import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import realism as R  # noqa: E402


def _gt():
    # id 1: frames 1,2,3,6 (gap of 2); id 2: frames 1,2
    rows = [[1, 1, 0, 0, 10, 10], [2, 1, 3, 4, 10, 10], [3, 1, 3, 4, 10, 10],
            [6, 1, 3, 4, 10, 10], [1, 2, 50, 50, 20, 20], [2, 2, 50, 50, 20, 20]]
    return np.array(rows, float)


def test_speeds_and_gaps():
    g = _gt()
    assert sorted(R.speeds(g).tolist()) == [0.0, 0.0, 5.0]
    assert R.gap_lengths(g).tolist() == [2.0]
    assert R.frame_cover(g, 10) == 0.4


def test_auc_and_logreg():
    assert R.auc_ranks([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert R.auc_ranks([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) == 0.5
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (100, 3)), rng.normal(3, 1, (100, 3))])
    y = np.array([0] * 100 + [1] * 100, float)
    m = R.fit_logreg(X, y)
    assert R.eval_scores(m(X), y)["accuracy"] > 0.95


def test_box_stats_and_hist(tmp_path):
    img = np.full((100, 100), 50, np.uint8)
    img[40:60, 40:60] = 200
    st = R.box_image_stats(img, (40, 40, 20, 20))
    assert abs(st["ring_brightness"] - 50) < 1e-6
    assert abs(st["contrast"] - 3.0) < 1e-6
    bgr = np.dstack([img] * 3)
    assert R.make_crop(bgr, (40, 40, 20, 20)).shape == (32, 32, 3)
    R.draw_hist(np.random.rand(50), np.random.rand(50) + 0.2, "t", tmp_path / "h.png")
    assert (tmp_path / "h.png").exists()


def test_split_modes():
    import random
    mk = lambda t: {"t": t}
    by = {"a": [mk(0.1), mk(0.9)]}
    tr, te, mode = R.split_samples(by, random.Random(0))
    assert mode == "by_time_within_clip" and len(tr) == 1 and len(te) == 1
    by = {c: [mk(0.5)] for c in "abcd"}
    tr, te, mode = R.split_samples(by, random.Random(0))
    assert mode == "by_clip" and len(tr) == 3 and len(te) == 1
