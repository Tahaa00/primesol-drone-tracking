"""Score labelled re-entries using the same ground-truth events for every run."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise

import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment


BOX_COLUMNS = ["X", "Y", "Width", "Height"]


@dataclass(frozen=True)
class Reentry:
    drone: int
    last_visible: int
    first_return: int
    before_start: int
    return_end: int
    other_drone_visible: bool

    @property
    def gap_frames(self):
        return self.first_return - self.last_visible - 1


def visible_runs(frames):
    first = last = frames[0]
    for frame in frames[1:]:
        if frame != last + 1:
            yield first, last
            first = frame
        last = frame
    yield first, last


def find_reentries(truth, min_gap=15, before_frames=30, return_frames=60):
    visible_count = truth.groupby(level="FrameId").size()
    events = []
    for drone, group in truth.groupby(level="Id"):
        frames = sorted(set(group.index.get_level_values("FrameId")))
        for (before_first, before_last), (after_first, after_last) in pairwise(visible_runs(frames)):
            if after_first - before_last - 1 >= min_gap:
                events.append(Reentry(
                    drone=int(drone),
                    last_visible=int(before_last),
                    first_return=int(after_first),
                    before_start=int(max(before_first, before_last - before_frames + 1)),
                    return_end=int(min(after_last, after_first + return_frames - 1)),
                    other_drone_visible=bool(visible_count[after_first] > 1),
                ))
    return sorted(events, key=lambda event: (event.first_return, event.drone))


def match_frames(truth, predictions, iou_threshold=0.5):
    """Choose the most valid box pairs per frame, then maximize their total IoU."""
    pred_frames = dict(tuple(predictions.groupby(level="FrameId")))
    matches = {}
    for frame, real in truth.groupby(level="FrameId"):
        predicted = pred_frames.get(frame)
        if predicted is None:
            continue
        overlaps = 1 - mm.distances.iou_matrix(
            real[BOX_COLUMNS].to_numpy(dtype=float),
            predicted[BOX_COLUMNS].to_numpy(dtype=float),
        )
        valid = overlaps >= iou_threshold - 1e-12
        # One more valid match always outranks any difference in total IoU.
        benefit = np.where(valid, 1 + min(overlaps.shape) + overlaps, 0)
        real_idx, pred_idx = linear_sum_assignment(benefit, maximize=True)
        real_ids = real.index.get_level_values("Id")
        pred_ids = predicted.index.get_level_values("Id")
        matches[int(frame)] = {
            int(real_ids[i]): int(pred_ids[j]) for i, j in zip(real_idx, pred_idx) if valid[i, j]
        }
    return matches


def score_reentries(events, matches):
    rows = []
    for event in events:
        # Counter breaks ties in insertion order. Look back from the exit so a
        # tie uses the ID observed closest to the exit.
        before = [
            matches[frame][event.drone]
            for frame in range(event.last_visible, event.before_start - 1, -1)
            if event.drone in matches.get(frame, {})
        ]
        anchor = Counter(before).most_common(1)[0][0] if before else None
        first = next((
            (frame, matches[frame][event.drone])
            for frame in range(event.first_return, event.return_end + 1)
            if event.drone in matches.get(frame, {})
        ), None)
        found_frame, returned_id = first if first else (None, None)
        on_other_drone = anchor is not None and any(
            drone != event.drone and identity == anchor
            for frame in range(event.last_visible + 1, found_frame or event.return_end + 1)
            for drone, identity in matches.get(frame, {}).items()
        )
        if anchor is None:
            outcome = "no_id_before_exit"
        elif first is None:
            outcome = "return_missed"
        elif returned_id != anchor:
            outcome = "different_id"
        elif on_other_drone:
            outcome = "id_used_by_another_drone"
        else:
            outcome = "same_id"
        rows.append({
            **asdict(event),
            "gap_frames": event.gap_frames,
            "id_before": anchor,
            "id_on_return": returned_id,
            "first_match": found_frame,
            "delay_frames": found_frame - event.first_return if first else None,
            "id_used_by_another_drone": on_other_drone,
            "outcome": outcome,
        })
    return rows
