"""Small NumPy-only, class-agnostic tracker; boxes are xyxy pixels."""
from dataclasses import dataclass

import numpy as np


@dataclass
class _Track:
    box: np.ndarray
    velocity: np.ndarray
    seen: int


class SimpleTracker:
    """Greedy IoU/centre matching with constant velocity and retained lost IDs.

    update() returns only observed boxes, as (id, xyxy) pairs. Frame indices
    must increase; velocity is pixels per frame. This is a placeholder, not Re-ID.
    """

    def __init__(self, max_lost=90, min_iou=0.1, max_distance=2.0):
        self.max_lost = max_lost
        self.min_iou = min_iou
        self.max_distance = max_distance
        self.tracks = {}
        self.next_id = 1
        self.frame = 0

    def update(self, boxes, frame=None):
        frame = self.frame + 1 if frame is None else frame
        if frame <= self.frame:
            raise ValueError("frame indices must increase")
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("boxes must have finite, positive xyxy dimensions")
        self.frame = frame
        # Keep IDs through max_lost missing frames (the next frame can match).
        self.tracks = {i: t for i, t in self.tracks.items()
                       if frame - t.seen <= self.max_lost + 1}
        candidates = []
        for ident, track in self.tracks.items():
            predicted = track.box + track.velocity * (frame - track.seen)
            lo = np.maximum(predicted[:2], boxes[:, :2])
            hi = np.minimum(predicted[2:], boxes[:, 2:])
            intersection = np.prod(np.maximum(hi - lo, 0), axis=1)
            area = np.prod(predicted[2:] - predicted[:2])
            union = area + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - intersection
            iou = intersection / np.maximum(union, 1e-9)
            centre = (predicted[:2] + predicted[2:]) / 2
            distances = np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - centre, axis=1)
            scale = max(float(np.linalg.norm(predicted[2:] - predicted[:2])), 1)
            distances /= scale
            for j in range(len(boxes)):
                if iou[j] >= self.min_iou or distances[j] <= self.max_distance:
                    candidates.append((1 - iou[j] + distances[j], ident, j))
        matched_tracks, matched_boxes = set(), {}
        for _, ident, j in sorted(candidates):
            if ident in matched_tracks or j in matched_boxes:
                continue
            track = self.tracks[ident]
            track.velocity = (boxes[j] - track.box) / (frame - track.seen)
            track.box, track.seen = boxes[j].copy(), frame
            matched_tracks.add(ident)
            matched_boxes[j] = ident
        result = []
        for j, box in enumerate(boxes):
            ident = matched_boxes.get(j)
            if ident is None:
                ident = self.next_id
                self.next_id += 1
                self.tracks[ident] = _Track(box.copy(), np.zeros(4), frame)
            result.append((ident, box.copy()))
        return result
