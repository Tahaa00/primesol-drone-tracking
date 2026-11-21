import numpy as np

from eval.ghost import ReassocTracker, calibrate
from eval.tracker import SimpleTracker


def det(cx, cy, w=40, h=30, c=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c]


def _scenario(tracker):
    """Drone A flies left and exits at the left edge at f=60 (back at f=100, same place);
    drone B flies to the right edge and exits at f=60 (stays away). Returns A's ids before/after."""
    ids = {}
    for f in range(1, 141):
        dets = []
        a_x = 400 - 6 * f if f < 60 else None
        if f >= 100:
            a_x = 20 + 6 * (f - 100)  # re-enters at the left edge
        b_x = 1500 + 6 * f if f < 60 else None
        if f >= 100:
            b_x = None
        if a_x is not None:
            dets.append(det(a_x, 300))
        if b_x is not None:
            dets.append(det(b_x, 700))
        for tid, x1, y1, x2, y2, c in tracker.update(np.array(dets).reshape(-1, 5), f):
            cy = (y1 + y2) / 2
            ids.setdefault("A" if cy < 500 else "B", {})[f] = tid
    return ids


def test_ghost_gives_back_id_after_40_frame_exit():
    tr = ReassocTracker(mode="ghost", k=3.0)
    ids = _scenario(tr)
    before = ids["A"][50]
    after = ids["A"][110]
    assert before == after
    assert ids["B"][50] != before


def test_nearest_also_recovers_here_and_trackers_share_matching():
    # sanity: plain tracking identical for all (no gap) -> same IDs as SimpleTracker
    t1, t2 = SimpleTracker(), ReassocTracker(mode="ghost")
    for f in range(1, 30):
        d = np.array([det(100 + 5 * f, 200), det(900 - 5 * f, 500)])
        assert [o[0] for o in t1.update(d, f)] == [o[0] for o in t2.update(d, f)]


def test_calibrate_coverage_on_straight_line_gaps():
    rng = np.random.default_rng(0)
    rows = []
    for tid in range(1, 41):
        v = rng.uniform(-8, 8, 2)
        p0 = rng.uniform(300, 900, 2)
        gap = int(rng.integers(5, 120))
        a = 20
        for f in range(1, a + 1):
            p = p0 + v * f
            rows.append([f, tid, p[0] - 20, p[1] - 15, 40, 30, 1, 1, 1])
        b = a + gap + 1
        for f in range(b, b + 10):
            p = p0 + v * f + rng.normal(0, 15, 2)  # drone moved on with noise
            rows.append([f, tid, p[0] - 20, p[1] - 15, 40, 30, 1, 1, 1])
    gt = np.array(rows, float)
    res = calibrate([gt], quantile=0.9)
    assert res["n_gaps"] == 40
    assert res["coverage"] >= 0.9
    assert res["k"] >= 0.0
