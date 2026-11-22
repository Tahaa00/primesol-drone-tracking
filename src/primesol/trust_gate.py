"""Causal per-track-ID CNN trust gate for real-time tracking."""
from collections import deque

import numpy as np


class TrustGate:
    """Suppress newly confirmed track IDs until their running-mean CNN score passes threshold.

    For each active observation at frame t whose track_id is not yet trusted,
    scores its box on the [t-2, t-1, t] frame stack with align="global" and
    prev_shift=None. Once an ID's mean score (over all scores so far when
    window is None, or the last `window` scores when set) reaches threshold, it
    is marked trusted and all current and future observations with that ID
    (including re-entries that keep the ID) are emitted immediately without CNN
    calls. Suppressed rows are never released later. State is forgotten once an
    ID is no longer live in the tracker.
    """

    def __init__(self, branch_filter, threshold: float, align: str = "global", window: int | None = None):
        if branch_filter is None:
            raise ValueError("branch_filter must not be None")
        if (isinstance(threshold, bool) or not np.isfinite(threshold)
                or not 0.0 <= float(threshold) <= 1.0):
            raise ValueError("threshold must be a finite number in [0, 1]")
        if align not in ("global", "local"):
            raise ValueError('align must be "global" or "local"')
        if window is not None and (
                isinstance(window, bool) or not isinstance(window, (int, np.integer)) or int(window) < 1):
            raise ValueError("window must be None or an integer >= 1")
        self.branch_filter = branch_filter
        self.threshold = float(threshold)
        self.align = align
        self.window = None if window is None else int(window)
        self._state: dict[int, list] = {}
        self.calls = 0
        self.patches = 0
        self.suppressed = 0

    def reset(self) -> None:
        self._state.clear()
        self.calls = 0
        self.patches = 0
        self.suppressed = 0

    def filter(self, frames, tracks, live_tracks):
        live_ids = {t.track_id if hasattr(t, "track_id") else t for t in live_tracks}
        live_ids.discard(None)
        if self._state:
            self._state = {tid: st for tid, st in self._state.items() if tid in live_ids}

        emitted = []
        untrusted = []
        for track in tracks:
            tid = track.track_id
            if tid is None:
                raise ValueError("TrustGate requires assigned track IDs")
            state = self._state.get(tid)
            if state is None:
                state = [0.0 if self.window is None else deque(maxlen=self.window), 0, False]
                self._state[tid] = state
            if state[2]:
                emitted.append(track)
            else:
                untrusted.append(track)

        if untrusted:
            boxes = np.array([t.xyxy for t in untrusted], dtype=np.float32)
            scores = self.branch_filter.score(frames, boxes, align=self.align, prev_shift=None)
            self.calls += 1
            self.patches += len(untrusted)
            for track, score in zip(untrusted, scores):
                state = self._state[track.track_id]
                if self.window is None:
                    state[0] += float(score)
                    state[1] += 1
                    mean = state[0] / state[1]
                else:
                    state[0].append(float(score))
                    mean = sum(state[0]) / len(state[0])
                if mean >= self.threshold:
                    state[2] = True
                    emitted.append(track)
                else:
                    self.suppressed += 1

        return sorted(emitted, key=lambda t: (t.frame, t.track_id))
