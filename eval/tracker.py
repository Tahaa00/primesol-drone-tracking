"""Small constant-velocity tracker with an optional N-ID rule (max_drones)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6


class _Track:
    __slots__ = ("id", "c", "wh", "v", "last", "hits", "misses", "conf", "box")

    def __init__(self, tid, box, conf, frame):
        self.id = tid
        self.hits = 1
        self.misses = 0
        self.v = np.zeros(2)
        self.set_box(box, conf, frame, init=True)

    def set_box(self, box, conf, frame, init=False):
        c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        if not init:
            dt = max(frame - self.last, 1)
            self.v = 0.5 * self.v + 0.5 * (c - self.c) / dt
        self.c = c
        self.wh = np.array([box[2] - box[0], box[3] - box[1]], dtype=float)
        self.last = frame
        self.conf = conf
        self.box = np.asarray(box, dtype=float)

    def predict(self, frame, max_dt=30):
        dt = min(max(frame - self.last, 0), max_dt)
        return self.c + self.v * dt


def _box_at(c, wh):
    return np.array([c[0] - wh[0] / 2, c[1] - wh[1] / 2, c[0] + wh[0] / 2, c[1] + wh[1] / 2])


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class SimpleTracker:
    def __init__(self, max_drones=None, max_age=300, iou_thr=0.1, dist_px=150, min_hits=2, conf_thr=0.2):
        self.max_drones = None if max_drones in (None, "auto") else int(max_drones)
        self.max_age, self.iou_thr, self.dist_px = max_age, iou_thr, dist_px
        self.min_hits, self.conf_thr = min_hits, conf_thr
        self.tracks: list[_Track] = []
        self._next_id = 1

    def settings(self):
        return {"max_drones": self.max_drones, "max_age": self.max_age, "iou_thr": self.iou_thr,
                "dist_px": self.dist_px, "min_hits": self.min_hits, "conf_thr": self.conf_thr}

    def _new_id(self):
        if self.max_drones is None:
            tid = self._next_id
            self._next_id += 1
            return tid
        used = {t.id for t in self.tracks}
        for i in range(1, self.max_drones + 1):
            if i not in used:
                return i
        return None

    def update(self, dets, frame_idx):
        dets = np.asarray(dets, dtype=float).reshape(-1, 5) if np.size(dets) else np.zeros((0, 5))
        dets = dets[dets[:, 4] >= self.conf_thr]
        dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        if self.max_drones is not None:
            dets = dets[: self.max_drones]
        nt, nd = len(self.tracks), len(dets)
        preds = [t.predict(frame_idx) for t in self.tracks]

        matched_t, matched_d = {}, set()
        if nt and nd:
            cost = np.full((nt, nd), _BIG)
            for i, t in enumerate(self.tracks):
                pbox = _box_at(preds[i], t.wh)
                for j in range(nd):
                    d = dets[j]
                    dc = np.array([(d[0] + d[2]) / 2, (d[1] + d[3]) / 2])
                    dist = float(np.linalg.norm(dc - preds[i]))
                    size = max(np.sqrt(max(d[2] - d[0], 1) * max(d[3] - d[1], 1)), 1.0)
                    limit = self.dist_px * max(1.0, size / 50.0) * (1 + min(t.misses, 30) / 10.0)
                    iou = _iou(pbox, d[:4])
                    if iou >= self.iou_thr or dist < limit:
                        cost[i, j] = 0.5 * (1 - iou) + 0.5 * min(dist / limit, 1.0)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < _BIG:
                    matched_t[i] = j
                    matched_d.add(j)
        for i, j in matched_t.items():
            t = self.tracks[i]
            t.set_box(dets[j, :4], float(dets[j, 4]), frame_idx)
            t.hits += 1
            t.misses = 0

        # unmatched detections: N-ID rule or new ids
        for j in range(nd):
            if j in matched_d:
                continue
            d = dets[j]
            if self.max_drones is not None:
                dormant = [i for i in range(nt) if i not in matched_t and self.tracks[i].hits >= self.min_hits]
                if dormant:
                    dc = np.array([(d[0] + d[2]) / 2, (d[1] + d[3]) / 2])
                    i = min(dormant, key=lambda k: np.linalg.norm(preds[k] - dc))
                    t = self.tracks[i]
                    t.set_box(d[:4], float(d[4]), frame_idx)
                    t.hits += 1
                    t.misses = 0
                    matched_t[i] = j
                    continue
            tid = self._new_id()
            if tid is None:
                continue  # all N ids active: drop
            self.tracks.append(_Track(tid, d[:4], float(d[4]), frame_idx))
            matched_t[len(self.tracks) - 1] = j

        out = []
        keep = []
        for i, t in enumerate(self.tracks):
            if i in matched_t:
                if t.hits >= self.min_hits:
                    out.append((t.id, *map(float, t.box), t.conf))
                keep.append(t)
                continue
            t.misses += 1
            if t.hits < self.min_hits or t.misses > self.max_age:
                continue  # tentative lost, or too old
            keep.append(t)
        self.tracks = keep
        return out
