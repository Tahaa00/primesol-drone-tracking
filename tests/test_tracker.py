import numpy as np

from eval.tracker import SimpleTracker


def det(cx, cy, w=40, h=30, c=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c]


def test_crossing_boxes_keep_ids():
    t = SimpleTracker()
    ids = {}
    for f in range(1, 61):
        a = det(100 + 15 * f, 300 + 4 * f)  # moving right/down
        b = det(1000 - 15 * f, 300 - 4 * f + 120)  # moving left/up, crosses a
        out = t.update(np.array([a, b]), f)
        for tid, x1, y1, x2, y2, c in out:
            ids.setdefault(tid, []).append((f, (x1 + x2) / 2))
    assert set(ids) == {1, 2}
    # each id's x must be monotone: no identity swap at the crossing
    for tid, pts in ids.items():
        xs = [x for _, x in pts]
        assert xs == sorted(xs) or xs == sorted(xs, reverse=True)


def test_max_drones_never_creates_third_id():
    t = SimpleTracker(max_drones=2)
    seen = set()
    for f in range(1, 40):
        dets = [det(200 + f, 200), det(900 - f, 700), det(1500, 100 + f, c=0.8)]
        seen |= {o[0] for o in t.update(np.array(dets), f)}
    assert seen <= {1, 2} and seen == {1, 2}


def test_leave_50_frames_gets_old_id_back():
    t = SimpleTracker(max_drones=2)
    first = {}
    for f in range(1, 100):
        dets = [det(200 + 2 * f, 200)]
        if not 30 <= f < 80:  # drone B gone for 50 frames
            dets.append(det(1500 - 3 * f, 800))
        for o in t.update(np.array(dets), f):
            first.setdefault(o[0], []).append(f)
        if f == 25:
            idb = [tr.id for tr in t.tracks if tr.c[0] > 1000][0]
    assert 80 + 1 in first[idb] or any(x >= 80 for x in first[idb])
    assert set(first) == {1, 2}
    # id B reappears at a position far from its prediction, still same id
    assert min(x for x in first[idb] if x >= 80) <= 81


def test_auto_mode_new_ids_and_low_conf_dropped():
    t = SimpleTracker()
    out = []
    for f in range(1, 6):
        out = t.update(np.array([det(100 + f, 100), det(800, 500, c=0.05)]), f)
    assert [o[0] for o in out] == [1]
    for f in range(6, 10):
        out = t.update(np.array([det(100 + f, 100), det(1500, 900)]), f)
    assert sorted(o[0] for o in out) == [1, 2]
