"""All SkyTracker naming/coordinate coupling lives in this optional adapter.

on_frame accepts image Detection objects or xyxy[,score] rows, as cloud.step
does. cost candidates are sky cx,cy,w,h tuples or attribute records. If a
context exposes candidates (or cands), the entire batch is scored once. Without
that optional context, candidate sky states are memoized at 0.01 px precision,
across all lost IDs. Frame detections are used only for negative information.
"""
import math

import numpy as np

from .cloud import PossibilityCloud, _affine

try:
    from .skytrack import ReentryTerm as _ReentryTerm
except ImportError:
    # The ID layer is developed separately; importing this module needs no tracker.
    _ReentryTerm = object


def _candidate(candidate):
    for name in ("sky_xywh", "xywh_sky"):
        if hasattr(candidate, name):
            return tuple(map(float, getattr(candidate, name)))
    if hasattr(candidate, "sky_cx"):
        return (float(candidate.sky_cx), float(candidate.sky_cy),
                float(getattr(candidate, "sky_w", getattr(candidate, "w", 0))),
                float(getattr(candidate, "sky_h", getattr(candidate, "h", 0))))
    if hasattr(candidate, "cx"):
        return tuple(float(getattr(candidate, name)) for name in ("cx", "cy", "w", "h"))
    return tuple(map(float, candidate))


class CloudReentryTerm(_ReentryTerm):
    """Duck-typed ReentryTerm; all times seconds and candidate velocities px/s.

    ``set_pd_map`` persists until replaced or cleared with None. Explicit
    on_frame pd_map overrides it for that frame. ``ctx.t_s`` identifies the cost
    frame; ctx.pd_map describes the already-applied frame observation, and is
    never applied again during matching. Call on_frame before asking for costs.

    Costs are bounded log odds relative to a new identity: equal old/new
    support contributes zero, strong old support contributes a negative cost.
    The new-ID contribution is zero in this relative convention. The tracker
    retains its own physical gates, birth cost and reuse margin.
    """

    def __init__(self, fps, img_w, img_h, cfg=None, seed=0, *, max_adjustment=1.0):
        if not np.isfinite(max_adjustment) or max_adjustment < 0:
            raise ValueError("max_adjustment must be finite and nonnegative")
        self.max_adjustment = float(max_adjustment)
        self.cloud = PossibilityCloud(fps, img_w, img_h, cfg, seed)
        self._pd_map = None
        self._t = None
        self._T = None
        self._cache = {}
        self._ids = []
        self._context_batch = None

    def _invalidate(self):
        self._cache.clear()
        self._ids = self.cloud.ids()
        self._context_batch = None

    def on_lost(self, track_id, cx, cy, vx, vy, w, h, t):
        self.cloud.start(track_id, cx, cy, vx, vy, w, h, t)
        self._invalidate()

    def set_pd_map(self, grid_or_None):
        self._pd_map = grid_or_None

    def on_frame(self, t, T_img2sky, blind, dets, img_w, img_h, pd_map=None):
        if not np.isfinite([img_w, img_h]).all() or min(img_w, img_h) <= 0:
            raise ValueError("image dimensions must be positive")
        self.cloud.img_w, self.cloud.img_h = int(img_w), int(img_h)
        self.cloud.step(t, T_img2sky, blind, dets, self._pd_map if pd_map is None else pd_map)
        self._t = float(t)
        if not blind:
            self._T = _affine(T_img2sky)[0].copy()
        self._invalidate()

    def on_drop(self, track_id, reason):
        self.cloud.drop(track_id)
        self._invalidate()

    @staticmethod
    def _key(candidate):
        return tuple(round(value, 2) for value in _candidate(candidate))

    def _score(self, boxes):
        if not boxes:
            return
        self._ids, probs = self.cloud.posterior(np.asarray(boxes, dtype=float))
        self._cache.update((self._key(box), row) for box, row in zip(boxes, probs))

    def _row(self, candidate, ctx=None):
        if ctx is not None:
            time = getattr(ctx, "t_s", self._t)
            if self._t is not None and time is not None and not math.isclose(time, self._t, rel_tol=0, abs_tol=1e-6):
                raise ValueError("ctx.t_s differs from on_frame; call on_frame for every frame")
            batch = getattr(ctx, "candidates", getattr(ctx, "cands", None))
            if batch is not None and batch is not self._context_batch:
                boxes = {self._key(c): _candidate(c) for c in batch}
                missing = [box for key, box in boxes.items() if key not in self._cache]
                self._score(missing)
                self._context_batch = batch
        key = self._key(candidate)
        if key not in self._cache:
            self._score([_candidate(candidate)])
        return self._cache[key]

    def probability_cost(self, old_probability, new_probability):
        """Finite log(P(new)/P(old)), capped before any experiment weight.

        Both zero means neither alternative has support and is neutral. A
        probability floor is numerical protection, never an identity veto.
        """
        old, new = float(old_probability), float(new_probability)
        if not np.isfinite([old, new]).all() or not 0 <= old <= 1 or not 0 <= new <= 1:
            raise ValueError("old/new probabilities must be finite and in [0,1]")
        floor = np.finfo(float).tiny
        relative = math.log(max(new, floor)) - math.log(max(old, floor))
        return float(np.clip(relative, -self.max_adjustment, self.max_adjustment))

    def cost(self, lost_track, candidate, ctx):
        row = self._row(candidate, ctx)
        track_id = getattr(lost_track, "id", getattr(lost_track, "track_id", lost_track))
        if track_id not in self._ids:
            return 0.0  # Missing optional evidence must not veto the baseline.
        probability = float(row[self._ids.index(track_id)])
        return self.probability_cost(probability, row[-1])

    def new_cost(self, candidate):
        """New-ID contribution in the relative convention used by cost()."""
        self._row(candidate)  # Preserve candidate validation and memoization.
        return 0.0

    def ghosts(self):
        """Sky ghosts for the radar mini-map (independent of the current camera)."""
        return self.cloud.get_ghosts()
