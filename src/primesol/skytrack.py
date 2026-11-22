"""Detector-independent identity tracking in camera-stabilised sky coordinates.

Only measured detections are emitted. Opt-in output support confirmation,
``backfill`` and ``birth_guard`` LOST reuse can return earlier observations;
sort by Track.frame. ``realtime`` suppresses these earlier observations forever.
No image, detector, or stabilizer dependency is needed to run this module.
"""
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import Track


@dataclass
class TrackerConfig:
    """Physical defaults, shared across resolutions, drone counts and frame rates.

    *_s are seconds; *_boxes_* use the drone's largest box dimension as one
    length unit. Noise is in box lengths (position), boxes/s (velocity), or
    boxes/s**1.5 (continuous white acceleration). Gates, weights, costs and
    score thresholds are dimensionless. min_noise_px is a sky-pixel floor.
    Confirmation requires birth-score observations spanning confirm_s inside
    confirm_window_s. detection_iou_gate is image-box overlap / union in [0, 1].
    """

    hi: float = 0.5
    lo: float = 0.05
    birth: float = 0.5
    confirm_s: float = 0.10
    confirm_window_s: float = 0.35
    tentative_miss_s: float = 0.15
    active_miss_s: float = 0.20
    lost_expire_s: float = 20.0
    velocity_decay_s: float = 0.8
    size_s: float = 0.2
    history_s: float = 2.0
    measurement_noise_boxes: float = 0.15
    min_noise_px: float = 1.0
    initial_velocity_boxes_s: float = 8.0
    process_noise_boxes_s: float = 24.0
    blind_noise_multiplier: float = 4.0
    match_gate: float = 3.5
    size_ratio_gate: float = 3.0
    match_size_weight: float = 0.6
    match_motion_weight: float = 0.0
    match_motion_window_s: float = 0.4
    lost_growth_boxes_s: float = 3.0
    reentry_uncertainty_boxes: float = 0.75
    max_speed_boxes_s: float = 12.0
    speed_margin_boxes: float = 2.0
    position_weight: float = 1.0
    size_weight: float = 1.0
    motion_weight: float = 0.3
    birth_cost: float = 3.0
    reuse_margin: float = 0.4
    cardinality_slack: int = 1
    cardinality_penalty: float = 0.2
    detection_iou_gate: float = 0.5
    # All new recovery controls preserve the deployed behavior at zero/default.
    reentry_gate_growth: float = 0.0
    appearance_weight: float = 0.0
    appearance_gallery_k: int = 5
    appearance_sample_s: float = 1.0
    appearance_tiebreak: dict | None = None  # margin, weight (0=rank only), pooling
    low_revive_score: float = 0.0  # zero disables LOST-only weak recovery
    revival_size_gate: float = 0.0  # zero disables conditional wider gate
    # Image-edge evidence for returns; edge_margin_px=0 disables all of it. A box
    # side within edge_margin_px of the image border touches that edge. A drone
    # that left through an edge usually comes back through the same edge, and
    # both boxes are cut by the border then, so their sizes are unreliable.
    # Defaults (4 px, bonus 1.0, gate 5.0) were adopted on 2026-11-21 after the
    # cal500 cache, simulation and leave-one-video-out checks in docs/RESULTS.md.
    edge_margin_px: float = 4.0
    edge_same_bonus: float = 1.0  # subtracted when exit and entry share an edge
    edge_same_size_gate: float = 5.0  # size gate for same-edge returns; zero keeps size_ratio_gate
    edge_mismatch_penalty: float = 0.0  # opt-in; hurt practice IDF1 (edge vs mid-image or other edge)
    edge_full_size: bool = False  # opt-in; hurt practice IDF1 (sizes from uncut boxes only)
    backfill: bool = False
    reentry_terms: list["ReentryTerm"] = field(default_factory=list)

    # Opt-in continuity: bounded widening per missed frame; stale active reuse.
    continuity: str = "off"
    continuity_reuse_frames: int = 2
    continuity_gate_growth: float = 0.5
    reentry_size_gate_mode: str = "fixed"  # fixed preserves legacy sqrt growth
    reentry_size_gate_max: float = 6.0  # absolute ratio cap in growing mode only
    birth_guard: str = "off"  # on: movement-gated birth + short LOST reuse
    birth_guard_motion_boxes: float = 0.1  # measured displacement / box size
    # Opt-in until paired real-cache/Pi validation; append to preserve positional config.
    match_uncertainty_penalty: bool = False

    # Opt-in short-gap re-entry using coherent fast motion on both sides.
    reentry_motion_bridge: bool = False
    # Allow coherent measured fast flight to expand the visible velocity cap.
    active_velocity_evidence: bool = False
    # Measured active-ID support (hits/fps). Legacy mode releases held boxes;
    # realtime suppresses them permanently; zero preserves ungated output.
    output_min_support_s: float = 0.0
    # During same-border re-entry, a still-clipped box gives a lower bound
    # on its extent perpendicular to the border.
    clipped_reentry_size: bool = False
    # Strict current-frame output: tentative/support observations are discarded,
    # never held for promotion. Seconds count measured active-ID hits / fps.
    realtime: bool = False
    output_min_support_frames: int = 0

    @property
    def appearance_enabled(self):
        return bool(self.appearance_weight or self.appearance_tiebreak is not None)

    def __post_init__(self):
        if not isinstance(self.realtime, bool):
            raise ValueError("realtime must be bool")
        if (not isinstance(self.output_min_support_frames, int)
                or isinstance(self.output_min_support_frames, bool)
                or self.output_min_support_frames < 0):
            raise ValueError("output_min_support_frames must be a nonnegative integer")
        if self.output_min_support_frames and not self.realtime:
            raise ValueError("output_min_support_frames requires realtime")
        if not isinstance(self.clipped_reentry_size, bool):
            raise ValueError("clipped_reentry_size must be bool")
        if not isinstance(self.active_velocity_evidence, bool):
            raise ValueError("active_velocity_evidence must be bool")
        if not np.isfinite(self.output_min_support_s) or self.output_min_support_s < 0:
            raise ValueError("output_min_support_s must be finite and nonnegative")
        if not isinstance(self.reentry_motion_bridge, bool):
            raise ValueError("reentry_motion_bridge must be bool")
        if not isinstance(self.match_uncertainty_penalty, bool):
            raise ValueError("match_uncertainty_penalty must be bool")
        if self.continuity not in {"off", "on"}:
            raise ValueError("continuity must be off or on")
        if (not isinstance(self.continuity_reuse_frames, int)
                or isinstance(self.continuity_reuse_frames, bool)
                or self.continuity_reuse_frames < 0
                or not np.isfinite(self.continuity_gate_growth)
                or self.continuity_gate_growth < 0):
            raise ValueError("Invalid continuity reuse frames or gate growth")
        if self.birth_guard not in {"off", "on"}:
            raise ValueError("birth_guard must be off or on")
        if not 0 <= self.lo <= self.hi <= 1 or not self.lo <= self.birth <= 1:
            raise ValueError("Require 0 <= lo <= hi <= 1 and lo <= birth <= 1")
        if (not np.isfinite(self.low_revive_score) or
                (self.low_revive_score != 0 and not self.lo <= self.low_revive_score < self.birth)):
            raise ValueError("low_revive_score must be zero or between lo and birth")
        if (not np.isfinite(self.revival_size_gate) or
                (self.revival_size_gate != 0 and self.revival_size_gate < self.size_ratio_gate)):
            raise ValueError("revival_size_gate must be zero or at least size_ratio_gate")
        if self.reentry_size_gate_mode not in ("fixed", "growing"):
            raise ValueError("reentry_size_gate_mode must be fixed or growing")
        if (not np.isfinite(self.reentry_size_gate_max) or self.reentry_size_gate_max <= 1
                or (self.reentry_size_gate_mode == "growing"
                    and self.reentry_size_gate_max < self.size_ratio_gate)):
            raise ValueError("reentry_size_gate_max must exceed one and cover the growing base gate")
        if self.appearance_tiebreak is not None:
            t = self.appearance_tiebreak
            if (set(t) != {"margin", "weight", "pooling"}
                    or not np.isfinite(t["margin"]) or t["margin"] <= 0
                    or not np.isfinite(t["weight"]) or t["weight"] < 0
                    or t["pooling"] not in {"centroid", "nearest"}
                    or self.appearance_weight):
                raise ValueError("Invalid appearance_tiebreak or conflicting legacy weight")
        positive = ("confirm_window_s", "tentative_miss_s", "active_miss_s",
                    "lost_expire_s", "velocity_decay_s", "size_s", "history_s",
                    "measurement_noise_boxes", "min_noise_px", "initial_velocity_boxes_s",
                    "process_noise_boxes_s", "blind_noise_multiplier", "match_gate",
                    "lost_growth_boxes_s", "reentry_uncertainty_boxes", "max_speed_boxes_s",
                    "birth_cost", "match_motion_window_s", "appearance_sample_s")
        nonnegative = ("confirm_s", "match_size_weight", "speed_margin_boxes",
                       "position_weight", "size_weight", "motion_weight", "reuse_margin",
                       "cardinality_slack", "cardinality_penalty", "match_motion_weight",
                       "appearance_weight", "reentry_gate_growth", "birth_guard_motion_boxes",
                       "edge_margin_px", "edge_same_bonus", "edge_mismatch_penalty")
        if any(not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError("Time scales, noise, gates and birth_cost must be finite and positive")
        if any(not np.isfinite(getattr(self, k)) or getattr(self, k) < 0 for k in nonnegative):
            raise ValueError("Durations, weights, margins and slack must be finite and nonnegative")
        if not isinstance(self.appearance_gallery_k, int) or self.appearance_gallery_k < 1:
            raise ValueError("appearance_gallery_k must be a positive integer")
        if (not np.isfinite(self.size_ratio_gate) or self.size_ratio_gate <= 1
                or not 0 < self.detection_iou_gate <= 1
                or self.confirm_s > self.confirm_window_s
                or self.lost_expire_s <= self.active_miss_s):
            raise ValueError("Invalid size gate, confirmation window, or lost lifetime")
        if (not np.isfinite(self.edge_same_size_gate) or
                (self.edge_same_size_gate != 0 and self.edge_same_size_gate < self.size_ratio_gate)):
            raise ValueError("edge_same_size_gate must be zero or at least size_ratio_gate")

    @property
    def edge_enabled(self):
        return self.edge_margin_px > 0


@dataclass
class TrackState:
    """Hook-visible sky state; history entries reserve crop and feature slots.

    track_id is None until joint confirmation. last_position/last_velocity are
    the last measured state, preserved while LOST predictions move and decay.
    """

    x: np.ndarray
    P: np.ndarray
    size: np.ndarray
    created: float
    last_seen: float
    last_position: np.ndarray
    last_velocity: np.ndarray
    track_id: int | None = None
    status: str = "tentative"
    hits: deque = field(default_factory=deque)
    pending: list[Track] = field(default_factory=list)
    history: deque = field(default_factory=deque)
    score: float = 0.0
    appearance_gallery: deque = field(default_factory=deque)
    appearance_sampled: float = -np.inf
    appearance_box: np.ndarray | None = None
    appearance_query: np.ndarray | None = None
    # Edge evidence (only filled when TrackerConfig.edge_margin_px > 0).
    entry_edges: frozenset = frozenset()  # edges touched while tentative
    exit_edges: frozenset = frozenset()  # edges touched by the last box before LOST
    last_edges: frozenset = frozenset()
    full_size: np.ndarray | None = None  # sky size from boxes not cut by the border

    birth_origin: np.ndarray | None = None  # last movement anchor: image + sky
    birth_motion_at: float = -np.inf

    @property
    def id(self):
        return self.track_id

    @property
    def cx(self):
        return float(self.x[0])

    @property
    def cy(self):
        return float(self.x[1])

    @property
    def w(self):
        return float(self.size[0])

    @property
    def h(self):
        return float(self.size[1])


@dataclass(frozen=True)
class ReentryContext:
    frame: int
    time_s: float
    fps: float
    img_w: int
    img_h: int
    T_img2sky: np.ndarray
    blind: bool
    active_ids: frozenset[int]
    pd_map: np.ndarray | None = None

    @property
    def t_s(self):
        return self.time_s


class ReentryTerm:
    """Optional evidence with no-op lifecycle defaults; +inf cost vetoes reuse.

    Positions/sizes are sky pixels, velocities sky pixels/second, times seconds.
    on_frame receives image-pixel detections and the current image-to-sky affine.
    ctx.pd_map is an optional float32 image-space detection-probability grid in
    [0, 1]; the core tracker does not estimate one and supplies None.
    """

    def on_lost(self, track_id, cx_sky, cy_sky, vx_sky, vy_sky, w, h, t_s):
        pass

    def on_frame(self, t_s, T_img2sky, blind, dets, img_w, img_h):
        pass

    def on_drop(self, track_id, reason):
        """Remove term state: reason is 'reacquired' or 'expired'."""
        pass

    def cost(self, lost_track: TrackState, candidate: TrackState,
             ctx: ReentryContext) -> float:
        return 0.0


class SkyTracker:
    def __init__(self, fps, img_w, img_h, cfg=None, reentry_terms=None, appearance=None):
        if not np.isfinite(fps) or fps <= 0 or img_w <= 0 or img_h <= 0:
            raise ValueError("fps and image dimensions must be positive")
        self.fps, self.img_w, self.img_h = float(fps), int(img_w), int(img_h)
        self.cfg = cfg if cfg is not None else TrackerConfig()
        if reentry_terms is not None:
            self.cfg = replace(self.cfg, reentry_terms=list(reentry_terms))
        if self.cfg.appearance_enabled and appearance is None:
            raise ValueError("Appearance requires an appearance embedder")
        self.appearance = appearance
        self._appearance_frame = None
        self.reentry_terms = self.cfg.reentry_terms
        self.tracks: list[TrackState] = []
        self.frame = 0
        self.ids_created = 0
        self.max_simultaneous = 0
        self.reentries = 0
        self._dt = 1 / self.fps
        self._motion_blind = False
        self._output_support = {}

    def pending_output_frames(self) -> set[int]:
        """Frames that may still gain a measured box in a later step."""
        if self.cfg.realtime:
            return set()
        frames = {obs.frame for _, held in self._output_support.values()
                  if held for obs in held}
        if self.cfg.backfill or self.cfg.birth_guard == "on":
            frames.update(obs.frame for track in self.tracks for obs in track.pending)
        return frames

    def _notify_terms(self, method, *args):
        for term in self.cfg.reentry_terms:
            # Preserve legacy duck-typed, cost-only constructor terms.
            callback = getattr(term, method, None)
            if callback is not None:
                callback(*args)

    def _noise(self, size):
        return max(self.cfg.min_noise_px, self.cfg.measurement_noise_boxes * max(size)) ** 2

    def _observed_velocity(self, track):
        """Recent coherent measurements can establish flight faster than the prior.

        Use at least three samples and reject fits with residual above two
        measurement-noise standard deviations. Bound expansion to four times
        the configured prior; blind/overlap observations never license it.
        """
        if not self.cfg.reentry_motion_bridge or self._motion_blind:
            return None
        samples = [h for h in track.history if h.get("motion_reliable", True)
                   and h["time_s"] >= track.last_seen - self.cfg.match_motion_window_s - 1e-9]
        if len(samples) < 3:
            return None
        times = np.array([h["time_s"] for h in samples])
        if times[-1] - times[0] < 2 * self._dt - 1e-9:
            return None
        points = np.array([h["centre"] for h in samples])
        times -= times.mean()
        velocity = times @ (points - points.mean(axis=0)) / (times @ times)
        residual = np.sqrt(np.mean(np.sum((points - points.mean(axis=0)
                                            - times[:, None] * velocity) ** 2, axis=1)))
        prior = self.cfg.max_speed_boxes_s * max(track.size)
        speed = np.linalg.norm(velocity)
        if speed <= prior or residual > 2 * np.sqrt(self._noise(track.size)):
            return None
        return velocity * min(1., 4 * prior / speed)

    def _bounded_velocity(self, velocity, size):
        # Use the same physical speed limit for prediction and re-entry gating.
        speed = np.linalg.norm(velocity)
        limit = self.cfg.max_speed_boxes_s * max(size)
        return velocity * (limit / speed) if speed > limit else velocity

    def _predict(self, track, now, blind):
        dt, cfg = self._dt, self.cfg
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        if cfg.active_velocity_evidence and track.status == "active" and not blind:
            velocity = track.x[2:]
            limit = cfg.max_speed_boxes_s * max(track.size)
            # Three consecutive, unambiguous measurements establish local speed.
            # Reject gaps, overlap and reversals; never relax LOST prediction.
            samples = list(track.history)[-3:]
            if (len(samples) == 3 and all(h.get("motion_reliable", True) for h in samples)
                    and all(abs(samples[i+1]["time_s"] - samples[i]["time_s"] - dt) < 1e-8
                            for i in range(2))):
                steps = np.diff([h["centre"] for h in samples], axis=0) / dt
                if np.dot(steps[0], steps[1]) > 0:
                    limit = max(limit, min(4 * limit, 2 * np.linalg.norm(steps.mean(axis=0))))
            speed = np.linalg.norm(velocity)
            track.x[2:] = velocity * (limit / speed) if speed > limit else velocity
        else:
            track.x[2:] = self._bounded_velocity(track.x[2:], track.size)
        if track.status == "lost":
            decay = np.exp(-dt / cfg.velocity_decay_s)
            F[0, 2] = F[1, 3] = cfg.velocity_decay_s * (1 - decay)
            F[2, 2] = F[3, 3] = decay
        track.x = F @ track.x
        q = (cfg.process_noise_boxes_s * max(track.size)) ** 2
        if blind:
            q *= cfg.blind_noise_multiplier
        Q = np.array([[dt**3 / 3, 0, dt**2 / 2, 0],
                      [0, dt**3 / 3, 0, dt**2 / 2],
                      [dt**2 / 2, 0, dt, 0], [0, dt**2 / 2, 0, dt]]) * q
        if track.status == "lost":
            gap = now - track.last_seen
            growth = (cfg.lost_growth_boxes_s * max(track.size)) ** 2
            Q[0, 0] += growth * (gap**2 - max(0, gap - dt)**2)
            Q[1, 1] += growth * (gap**2 - max(0, gap - dt)**2)
        track.P = F @ track.P @ F.T + Q

    def _observe(self, track, centre, size, box, score, now, motion_reliable=True):
        # Birth already initialises the position and covariance from this sample.
        if now > track.created:
            R = np.eye(2) * self._noise(size)
            S = track.P[:2, :2] + R
            K = np.linalg.solve(S, track.P[:2, :]).T
            track.x += K @ (centre - track.x[:2])
            # Joseph form preserves nonnegative uncertainty through long sequences.
            A = np.eye(4)
            A[:, :2] -= K
            track.P = A @ track.P @ A.T + K @ R @ K.T
        alpha = 1 - np.exp(-(now - track.last_seen) / self.cfg.size_s)
        track.size += alpha * (size - track.size)
        track.last_seen = now
        track.last_position = centre.copy()
        track.last_velocity = track.x[2:].copy()
        track.score = float(score)
        # A single confident seed followed only by weak clutter is not evidence
        # of a persistent new object. Low scores can maintain an existing ID.
        if score >= self.cfg.birth:
            track.hits.append(now)
        while track.hits and now - track.hits[0] > self.cfg.confirm_window_s + 1e-9:
            track.hits.popleft()
        while track.history and track.history[0]["time_s"] < now - self.cfg.history_s:
            track.history.popleft()
        track.history.append({"time_s": now, "centre": centre.copy(), "crop": None, "feature": None,
                              "motion_reliable": bool(motion_reliable)})
        observation = Track(track.track_id or 0, self.frame, box.copy(), float(score))
        if (not self.cfg.realtime and track.status == "tentative"
                and (self.cfg.backfill or self.cfg.birth_guard == "on")):
            track.pending.append(observation)
            # Guard buffering is bounded; only a short LOST reuse is backfilled.
            if not self.cfg.backfill:
                while track.pending and self.frame - track.pending[0].frame > self.cfg.confirm_window_s * self.fps:
                    track.pending.pop(0)
        return observation

    def _history_prediction(self, track):
        """Fit recent observed sky positions; uncertain/turning fits get less weight."""
        if self._motion_blind:
            return None
        window = self.cfg.match_motion_window_s
        reliable = [h for h in track.history if h.get("motion_reliable", True)]
        if not reliable:
            return None
        observations = [h for h in reliable
                        if h["time_s"] >= reliable[-1]["time_s"] - window - 1e-9]
        if len(observations) < 3:
            return None
        times = np.array([h["time_s"] for h in observations])
        span = times[-1] - times[0]
        if span + 1e-9 < window / 2:
            return None
        points = np.array([h["centre"] for h in observations])
        centred_time = times - times.mean()
        time_variance = centred_time @ centred_time
        if time_variance <= 0:
            return None
        centre = points.mean(axis=0)
        velocity = self._bounded_velocity(centred_time @ (points - centre) / time_variance, track.size)
        fitted = centre + centred_time[:, None] * velocity
        sigma = np.sqrt(self._noise(track.size))
        residual = np.sqrt(np.mean((points - fitted) ** 2))
        signal = min(1., np.linalg.norm(velocity) * span / (3 * sigma))
        strength = signal / (1 + (residual / sigma) ** 2)
        now = self.frame * self._dt
        prediction = centre + velocity * (now - times.mean())
        scale = sigma * np.sqrt(1 + 1 / len(times) + (now - times.mean()) ** 2 / time_variance)
        return prediction, scale, strength

    def _match_costs(self, tracks, indices, centres, sizes):
        """Exact association costs/gates for nonempty inputs, also used by diagnostics."""
        indices = np.asarray(indices, dtype=int)
        means = np.array([t.x[:2] for t in tracks])
        variances = np.array([np.diag(t.P)[:2] for t in tracks])
        noise = np.maximum(self.cfg.min_noise_px,
                           self.cfg.measurement_noise_boxes * sizes[indices].max(axis=1)) ** 2
        delta = means[:, None, :] - centres[indices][None, :, :]
        distance = np.sqrt(np.sum(delta**2 / (variances[:, None, :] + noise[None, :, None]), axis=2))
        ratio = np.abs(np.log(sizes[indices][None, :, :] / np.array([t.size for t in tracks])[:, None, :]))
        costs = distance + self.cfg.match_size_weight * ratio.sum(axis=2)
        gates = self.cfg.match_gate
        if self.cfg.continuity == "on":
            missed = np.array([max(0, round(self.frame - t.last_seen * self.fps) - 1)
                               if t.status == "active" else 0 for t in tracks])
            gates = self.cfg.match_gate * (1 + np.minimum(1., self.cfg.continuity_gate_growth * missed))
            gates = gates[:, None]
        valid = (distance <= gates) & (ratio.max(axis=2) <= np.log(self.cfg.size_ratio_gate))
        if self.cfg.continuity == "on":
            # Reuse the gated matrix: no extra pairwise pass or assignment.
            protected = np.any(valid & np.array([t.status == "active" and m > 0
                                                for t, m in zip(tracks, missed)])[:, None], axis=0)
            tentative = np.array([t.status == "tentative" for t in tracks])
            valid &= ~(tentative[:, None] & protected[None, :])
        if self.cfg.match_uncertainty_penalty and len(tracks) > 1:
            # Mahalanobis distance alone rewards a diffuse prediction: a track
            # with a missed detection can take a well-localised neighbour's box.
            # Compare Gaussian uncertainty volumes only among admissible rivals
            # for this detection. Unique matches and equal volumes are unchanged.
            # The peak-density deficit is bounded by one, fitting the existing
            # dummy cost's margin without introducing a new rejection gate.
            columns = np.flatnonzero(valid.sum(axis=0) > 1)
            if len(columns):
                volume = 0.5 * np.log(variances[:, None, :] + noise[None, columns, None]).sum(axis=2)
                best = np.min(np.where(valid[:, columns], volume, np.inf), axis=0)
                deficit = -np.expm1(np.minimum(0., best[None, :] - volume))
                costs[:, columns] += np.where(valid[:, columns], deficit, 0.)
        motion_penalty = np.zeros(len(tracks))
        if self.cfg.match_motion_weight:
            # Use history only when measurements compete. A unique, gated match
            # remains available during genuine turns; history never adds a gate.
            ambiguous = (valid.sum(axis=1) > 1) | np.any(valid & (valid.sum(axis=0) > 1), axis=1)
            for row in np.flatnonzero(ambiguous):
                estimate = self._history_prediction(tracks[row])
                if estimate is None:
                    continue
                prediction, scale, strength = estimate
                error = np.linalg.norm(centres[indices] - prediction, axis=1) / scale
                motion_penalty[row] = self.cfg.match_motion_weight * strength
                costs[row] += motion_penalty[row] * np.minimum(error, 4.) / 4.
        penalty = self.cfg.match_gate + 2 * self.cfg.match_size_weight * np.log(self.cfg.size_ratio_gate) + 1
        if self.cfg.continuity == "on":
            penalty = float(gates.max()) + 2 * self.cfg.match_size_weight * np.log(self.cfg.size_ratio_gate) + 1
        return costs, valid, penalty + motion_penalty

    def _match(self, tracks, indices, centres, sizes):
        if not tracks or not len(indices):
            return [], list(tracks), list(indices)
        indices = np.asarray(indices, dtype=int)
        costs, valid, unmatched_costs = self._match_costs(tracks, indices, centres, sizes)
        # A dummy per track allows unmatched rows without infeasible assignments.
        augmented = np.full((len(tracks), len(indices) + len(tracks)), np.inf)
        augmented[:, :len(indices)] = np.where(valid, costs, np.inf)
        augmented[np.arange(len(tracks)), len(indices) + np.arange(len(tracks))] = unmatched_costs
        rows, cols = linear_sum_assignment(augmented)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if c < len(indices)]
        used_rows, used_cols = {r for r, _ in pairs}, {c for _, c in pairs}
        return ([(tracks[r], int(indices[c])) for r, c in pairs],
                [t for r, t in enumerate(tracks) if r not in used_rows],
                [int(i) for c, i in enumerate(indices) if c not in used_cols])

    def _reentry_cost(self, lost, candidate, ctx):
        cfg = self.cfg
        # Their observed lifetimes must not overlap, including buffered frames.
        if candidate.created <= lost.last_seen:
            return np.inf
        gap = ctx.time_s - lost.last_seen
        scale = max(lost.size)
        displacement = candidate.last_position - lost.last_position
        distance = np.linalg.norm(displacement)
        bridge = None
        if cfg.reentry_motion_bridge and gap <= cfg.history_s:
            before, after = self._observed_velocity(lost), self._observed_velocity(candidate)
            if before is not None and after is not None and np.dot(before, after) > 0:
                # Trapezoidal integration connects measured velocities across a
                # short gap, allowing acceleration without changing active matching.
                bridge = displacement - (before + after) * gap / 2
                tolerance = (cfg.speed_margin_boxes + cfg.match_gate) * max(scale, max(candidate.size))
                if np.linalg.norm(bridge) > tolerance:
                    bridge = None
        if (distance > scale * (cfg.max_speed_boxes_s * gap + cfg.speed_margin_boxes)
                and bridge is None):
            return np.inf
        if cfg.edge_full_size:
            # Boxes cut by the image border understate size; compare uncut sizes,
            # and give no size evidence while the candidate has only been seen cut.
            lost_size = lost.full_size if lost.full_size is not None else lost.size
            ratios = (np.zeros(2) if candidate.full_size is None
                      else np.abs(np.log(candidate.full_size / lost_size)))
        else:
            ratios = np.abs(np.log(candidate.size / lost.size))
            if (cfg.clipped_reentry_size and candidate.full_size is None
                    and len(candidate.last_edges) == 1
                    and candidate.last_edges == candidate.entry_edges == lost.exit_edges):
                axis = 0 if candidate.last_edges & {"left", "right"} else 1
                if candidate.size[axis] < lost.size[axis]:
                    ratios[axis] = 0.0
        # Size uncertainty grows with sqrt(seconds lost); unchanged at growth=0.
        size_gate = cfg.size_ratio_gate * (1 + cfg.reentry_gate_growth * np.sqrt(gap))
        if cfg.reentry_size_gate_mode == "growing":
            # Only the lost-ID gate changes; size costs and active matching stay intact.
            size_gate = min(cfg.reentry_size_gate_max,
                            cfg.size_ratio_gate * (1 + cfg.reentry_gate_growth * gap))
        if cfg.revival_size_gate and (gap >= cfg.history_s or self._edge_clipped(candidate) or self._edge_clipped(lost)):
            size_gate = max(size_gate, cfg.revival_size_gate)
        same_edge = cfg.edge_enabled and bool(lost.exit_edges & candidate.entry_edges)
        if cfg.edge_same_size_gate and same_edge:
            # Leaving and re-entering through the same border cuts both boxes.
            size_gate = max(size_gate, cfg.edge_same_size_gate)
        if cfg.reentry_size_gate_mode == "growing":
            # The growing-mode cap bounds every widened gate, including the edge gate.
            size_gate = min(size_gate, cfg.reentry_size_gate_max)
        if ratios.max() > np.log(size_gate):
            return np.inf
        variance = np.diag(lost.P)[:2] + np.diag(candidate.P)[:2]
        variance += (cfg.reentry_uncertainty_boxes * scale) ** 2
        if bridge is not None:
            # Unknown acceleration spans the two measured endpoint velocities.
            variance += ((after - before) * gap / 2) ** 2
        residual = candidate.x[:2] - lost.x[:2] if bridge is None else bridge
        position = np.sqrt(np.sum(residual ** 2 / variance))
        implied = displacement / max(gap, self._dt)
        # Direction and speed continuity are soft: a drone can turn off-screen.
        old_velocity = before if bridge is not None else self._bounded_velocity(lost.last_velocity, lost.size)
        velocity_scale = (max(np.linalg.norm(before), np.linalg.norm(after))
                          if bridge is not None else cfg.max_speed_boxes_s * scale)
        speed_fit = np.linalg.norm(implied - old_velocity) / velocity_scale
        old_speed, new_speed = np.linalg.norm(old_velocity), np.linalg.norm(candidate.x[2:])
        direction = 0.0
        if old_speed > self.cfg.min_noise_px and new_speed > self.cfg.min_noise_px:
            direction = 1 - np.clip(np.dot(old_velocity, candidate.x[2:]) / (old_speed * new_speed), -1, 1)
        cost = cfg.position_weight * position + cfg.size_weight * ratios.sum()
        cost += cfg.motion_weight * (speed_fit + direction)
        if bridge is not None:
            # Coherent motion at both endpoints is positive identity evidence;
            # a bounded bonus lets it compete with a diffuse, stale clutter ID.
            cost -= 1.0
        if cfg.edge_enabled:
            # Soft evidence after the physical gates: the same exit/entry edge
            # supports reuse; an edge exit returning mid-image (or vice versa)
            # or a different edge counts against it.
            exits, entries = lost.exit_edges, candidate.entry_edges
            if exits and entries and exits & entries:
                cost -= cfg.edge_same_bonus
            elif exits or entries:
                cost += cfg.edge_mismatch_penalty
        if cfg.appearance_weight and lost.appearance_gallery and self._appearance_eligible(candidate):
            from .appearance import unit_feature
            if candidate.appearance_query is None:
                candidate.appearance_query = unit_feature(self.appearance(self._appearance_frame, candidate.appearance_box))
            centroid = unit_feature(np.mean(lost.appearance_gallery, axis=0))
            # Bounded additive evidence only; physical gates always run first.
            cost += cfg.appearance_weight * float(np.clip(1 - centroid @ candidate.appearance_query, 0, 1))
        for term in self.cfg.reentry_terms:
            extra = float(term.cost(lost, candidate, ctx))
            if not np.isfinite(extra):
                return np.inf
            cost += extra
        return cost

    def _box_edges(self, box):
        m = self.cfg.edge_margin_px
        return frozenset(name for name, touches in (
            ("left", box[0] <= m), ("top", box[1] <= m),
            ("right", box[2] >= self.img_w - m), ("bottom", box[3] >= self.img_h - m)) if touches)

    def _edge_clipped(self, track):
        box = track.appearance_box
        return (box is not None and (box[0] <= 1 or box[1] <= 1
                or box[2] >= self.img_w - 1 or box[3] >= self.img_h - 1))

    def _tie_costs(self, costs, candidates, lost):
        """Only near-equal, already admissible LOST edges receive appearance."""
        settings = self.cfg.appearance_tiebreak
        if settings is None or not lost:
            return
        motion = costs[:, :len(lost)].copy()
        tied = np.zeros(motion.shape, dtype=bool)
        # A row has competing IDs; a column has candidates competing for one ID.
        for matrix, mask in [(motion, tied), (motion.T, tied.T)]:
            for values, flags in zip(matrix, mask):
                finite = np.flatnonzero(np.isfinite(values))
                if len(finite) < 2:
                    continue
                best = values[finite].min()
                near = finite[values[finite] <= best + settings["margin"] * max(abs(best), 1e-12)]
                if len(near) >= 2:
                    flags[near] = True
        from .appearance import unit_feature
        evidence = np.full(motion.shape, np.nan)
        for i, candidate in enumerate(candidates):
            indices = [j for j in np.flatnonzero(tied[i]) if lost[j].appearance_gallery]
            if not indices or not self._appearance_eligible(candidate):
                continue
            if candidate.appearance_query is None:
                candidate.appearance_query = unit_feature(self.appearance(self._appearance_frame, candidate.appearance_box))
            distances = []
            for j in indices:
                gallery = lost[j].appearance_gallery
                for k, feature in enumerate(gallery):
                    if callable(feature):
                        gallery[k] = unit_feature(feature())
                if settings["pooling"] == "nearest":
                    similarity = max(f @ candidate.appearance_query for f in gallery)
                else:
                    similarity = unit_feature(np.mean(gallery, axis=0)) @ candidate.appearance_query
                distances.append(float(np.clip(1 - similarity, 0, 1)))
            evidence[i, indices] = distances
            if settings["weight"]:
                costs[i, indices] += settings["weight"] * np.array(distances)
            else:
                # Permute the original motion costs: never open a gate or favor birth.
                ranked = np.argsort(distances, kind="stable")
                values = np.sort(motion[i, indices])
                costs[i, np.array(indices)[ranked]] = values

        if not settings["weight"]:
            # Also rank two queries vying for a single LOST ID. Rows with
            # multiple alternatives have already been ranked above.
            for j in range(len(lost)):
                rows = np.flatnonzero(np.isfinite(evidence[:, j]) &
                                      (np.isfinite(evidence).sum(axis=1) == 1))
                if len(rows) >= 2:
                    order = np.argsort(evidence[rows, j], kind="stable")
                    costs[rows[order], j] = np.sort(motion[rows, j])

    def _confirm(self, candidates, ctx, allow_birth=True):
        if not candidates:
            return
        lost = [t for t in self.tracks if t.status == "lost" or (
            self.cfg.continuity == "on" and t.status == "active"
            and round(ctx.frame - t.last_seen * self.fps) - 1 > self.cfg.continuity_reuse_frames)]
        cfg = self.cfg
        excess = max(0, self.ids_created - self.max_simultaneous - cfg.cardinality_slack)
        birth_cost = cfg.birth_cost + cfg.cardinality_penalty * excess
        costs = np.full((len(candidates), len(lost) + len(candidates)), np.inf)
        for i, candidate in enumerate(candidates):
            for j, previous in enumerate(lost):
                cost = self._reentry_cost(previous, candidate, ctx)
                if cost < birth_cost - cfg.reuse_margin:
                    costs[i, j] = cost
            costs[i, len(lost) + i] = birth_cost
        self._tie_costs(costs, candidates, lost)
        rows, cols = linear_sum_assignment(costs)
        reused = set()
        for row, col in zip(rows, cols):
            candidate = candidates[row]
            if col < len(lost):
                previous = lost[col]
                candidate.track_id = previous.track_id
                if cfg.edge_full_size and candidate.full_size is None and previous.full_size is not None:
                    candidate.full_size = previous.full_size.copy()
                if cfg.appearance_enabled:
                    candidate.appearance_gallery = deque(previous.appearance_gallery)
                    candidate.appearance_sampled = previous.appearance_sampled
                candidate.history = deque([*previous.history, *candidate.history])
                cutoff = ctx.time_s - cfg.history_s
                while candidate.history and candidate.history[0]["time_s"] < cutoff:
                    candidate.history.popleft()
                reused.add(id(previous))
                self.reentries += 1
                self._notify_terms("on_drop", previous.id, "reacquired")
            else:
                if not allow_birth or (cfg.birth_guard == "on" and
                        (not self._birth_moving(candidate, ctx.time_s) or not candidate.hits
                         or ctx.time_s - candidate.hits[0] + 1e-9 < cfg.confirm_s)):
                    continue
                self.ids_created += 1
                candidate.track_id = self.ids_created
            candidate.status = "active"
        self.tracks = [t for t in self.tracks if id(t) not in reused]

    def _birth_moving(self, track, now):
        """Birth requires observed movement in both image and sky coordinates.

        Static candidates wait from the start, so clutter cannot confirm before
        one second of evidence. Movement expires after 1s: an older motion burst
        cannot license a later static birth. Genuine hovering drones also wait.
        Only an anchor and timestamp are kept, with O(1) work per observation.
        """
        return now - track.birth_motion_at <= 1.0 + 1e-9

    def _appearance_eligible(self, track):
        box = track.appearance_box
        return (box is not None and track.score >= self.cfg.birth
                and box[0] > 1 and box[1] > 1 and box[2] < self.img_w - 1
                and box[3] < self.img_h - 1 and min(box[2:] - box[:2]) >= 4)

    def step(self, dets, T_img2sky, blind=False, frame_bgr=None) -> list[Track]:
        """Advance one frame; dets are image-space [x1,y1,x2,y2,score].

        T maps image points into first-frame sky coordinates. Unless realtime,
        with backfill=True,
        output_min_support_s or short birth_guard LOST reuse, Tracks can refer
        to previous frames; each (frame, ID) occurs once. Output confirmation
        counts measured samples / fps, so sparse sightings can wait longer
        than the configured duration. Unpromoted buffers expire with their ID.
        In realtime mode only current-frame observations can be returned; both
        support gates must pass, and tentative/support rows are never buffered.
        on_frame runs once before joint re-entry; visible IDs are excluded.
        """
        dets = np.asarray(dets, dtype=float)
        T = np.asarray(T_img2sky, dtype=float)
        if dets.ndim != 2 or dets.shape[1] != 5 or not np.isfinite(dets).all():
            raise ValueError("dets must be finite (N,5)")
        if T.shape != (2, 3) or not np.isfinite(T).all() or abs(np.linalg.det(T[:, :2])) < 1e-12:
            raise ValueError("T_img2sky must be a finite nonsingular (2,3) affine transform")
        if self.cfg.appearance_enabled:
            if frame_bgr is None or frame_bgr.shape != (self.img_h, self.img_w, 3):
                raise ValueError("Appearance requires the current BGR frame at source resolution")
            self._appearance_frame = frame_bgr
        self.frame += 1
        self._motion_blind = bool(blind)
        now, cfg = self.frame * self._dt, self.cfg
        self._notify_terms("on_frame", now, T.copy(), bool(blind), dets.copy(), self.img_w, self.img_h)
        dets = dets[(dets[:, 4] >= cfg.lo) & (dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])]
        centres = ((dets[:, :2] + dets[:, 2:4]) / 2) @ T[:, :2].T + T[:, 2]
        sizes = (dets[:, 2:4] - dets[:, :2]) * np.sqrt(abs(np.linalg.det(T[:, :2])))
        keep = []
        for track in self.tracks:
            gap = now - track.last_seen
            if track.status == "tentative" and gap > cfg.tentative_miss_s + 1e-9:
                continue
            became_lost = track.status == "active" and gap > cfg.active_miss_s + 1e-9
            if became_lost:
                track.status = "lost"
                track.exit_edges = track.last_edges
            self._predict(track, now, blind)
            if became_lost:
                self._notify_terms("on_lost", track.id, *track.x, *track.size, now)
            if gap > cfg.lost_expire_s + 1e-9:
                if track.status == "lost":
                    self._notify_terms("on_drop", track.id, "expired")
                continue
            keep.append(track)
        self.tracks = keep
        visible_tracks = [t for t in keep if t.status in {"active", "tentative"}]
        # Reserve measurements with a joint, gated assignment to predicted
        # active/tentative tracks before dedup. A reservation must also be a
        # nearest explanation within measurement noise: a permissive assignment
        # gate alone could give a duplicate to a nearby, currently missed drone.
        proposals, _, _ = self._match(visible_tracks, np.arange(len(dets)), centres, sizes)
        owners = {}
        if proposals:
            residuals = np.linalg.norm(np.array([t.x[:2] for t in visible_tracks])[:, None, :]
                                       - centres[None, :, :], axis=2)
            nearest = residuals.min(axis=0)
            for track, index in proposals:
                if np.linalg.norm(track.x[:2] - centres[index]) <= nearest[index] + np.sqrt(self._noise(sizes[index])):
                    owners[index] = id(track)
        order = np.argsort(-dets[:, 4], kind="stable")
        selected = []
        areas = np.prod(dets[:, 2:4] - dets[:, :2], axis=1)
        while len(order):
            index, rest = order[0], order[1:]
            selected.append(index)
            overlap = np.prod(np.maximum(0, np.minimum(dets[index, 2:4], dets[rest, 2:4])
                                        - np.maximum(dets[index, :2], dets[rest, :2])), axis=1)
            iou = overlap / (areas[index] + areas[rest] - overlap)
            distinct = np.array([index in owners and other in owners
                                 and owners[index] != owners[other] for other in rest], dtype=bool)
            order = rest[(iou <= cfg.detection_iou_gate) | distinct]
        dets, centres, sizes = dets[selected], centres[selected], sizes[selected]
        high = np.flatnonzero(dets[:, 4] >= cfg.hi)
        low = np.flatnonzero(dets[:, 4] < cfg.hi)
        # Include existing tentatives in each assignment: a nearby active track
        # must not consume their measurements merely because it is matched first.
        matches, unmatched, remaining_high = self._match(visible_tracks, high, centres, sizes)
        second, _, remaining_low = self._match(unmatched, low, centres, sizes)
        matches.extend(second)
        for index in [*remaining_high, *remaining_low]:
            if dets[index, 4] < cfg.birth:
                continue
            centre, size = centres[index], sizes[index]
            variance = self._noise(size)
            velocity_variance = (cfg.initial_velocity_boxes_s * max(size)) ** 2
            track = TrackState(x=np.r_[centre, 0.0, 0.0],
                               P=np.diag([variance, variance, velocity_variance, velocity_variance]),
                               size=size.copy(), created=now, last_seen=now,
                               last_position=centre.copy(), last_velocity=np.zeros(2))
            self.tracks.append(track)
            matches.append((track, index))
        observations, candidates = [], []
        short_candidates = []
        weak_candidates = []
        if cfg.low_revive_score:
            for index in [*remaining_high, *remaining_low]:
                if not cfg.low_revive_score <= dets[index, 4] < cfg.birth:
                    continue
                centre, size = centres[index], sizes[index]
                variance = self._noise(size)
                track = TrackState(x=np.r_[centre, 0., 0.],
                    P=np.diag([variance, variance, variance, variance]), size=size.copy(),
                    created=now, last_seen=now, last_position=centre.copy(),
                    last_velocity=np.zeros(2), appearance_box=dets[index, :4].copy())
                weak_candidates.append(track)
                matches.append((track, index))
        # Keep a separate reliable motion history while observations overlap.
        # Ordinary Kalman updates and emitted measurements are unaffected.
        motion_clear = np.full(len(dets), not blind, dtype=bool)
        if (cfg.match_motion_weight or cfg.reentry_motion_bridge or cfg.active_velocity_evidence) and len(dets) > 1:
            overlap = np.all(np.minimum(dets[:, None, 2:4], dets[None, :, 2:4])
                             > np.maximum(dets[:, None, :2], dets[None, :, :2]), axis=2)
            np.fill_diagonal(overlap, False)
            motion_clear &= ~overlap.any(axis=1)
        predicted_centres = np.array([t.x[:2].copy() for t in visible_tracks]).reshape(-1, 2)
        predicted_sizes = np.array([t.size for t in visible_tracks]).reshape(-1, 2)
        visible_objects = np.array([id(t) for t in visible_tracks])
        for track, index in matches:
            reliable = bool(motion_clear[index])
            if reliable and (cfg.match_motion_weight or cfg.reentry_motion_bridge or cfg.active_velocity_evidence) and len(visible_tracks) > 1:
                nearby = np.all(np.abs(predicted_centres - centres[index])
                                < (predicted_sizes + sizes[index]) / 2, axis=1)
                reliable = not np.any(nearby & (visible_objects != id(track)))
            observation = self._observe(track, centres[index], sizes[index], dets[index, :4],
                                        dets[index, 4], now, motion_reliable=reliable)
            if cfg.appearance_enabled or cfg.revival_size_gate or cfg.birth_guard == "on":
                track.appearance_box = dets[index, :4].copy()
                track.appearance_query = None
            if cfg.edge_enabled:
                edges = self._box_edges(dets[index, :4])
                track.last_edges = edges
                if track.status == "tentative":
                    track.entry_edges = track.entry_edges | edges
                if not edges:
                    size = sizes[index]
                    track.full_size = size.copy() if track.full_size is None else track.full_size + .3 * (size - track.full_size)
            observations.append((track, observation))
            if cfg.birth_guard == "on" and track.status == "tentative":
                # Measured displacement only; predicted drift is not evidence.
                image_centre = (dets[index, :2] + dets[index, 2:4]) / 2
                point = np.r_[image_centre, centres[index]]
                if track.birth_origin is None:
                    track.birth_origin = point
                else:
                    image_scale = max(dets[index, 2:4] - dets[index, :2])
                    scale = np.array([image_scale, image_scale, max(sizes[index]), max(sizes[index])])
                    motion = (point - track.birth_origin) / scale
                    if (np.linalg.norm(motion[:2]) > cfg.birth_guard_motion_boxes
                            and np.linalg.norm(motion[2:]) > cfg.birth_guard_motion_boxes):
                        track.birth_origin = point
                        track.birth_motion_at = now
                if (now - track.created + 1e-9 < cfg.confirm_s
                        and track.hits and dets[index, 4] >= cfg.birth):
                    short_candidates.append(track)
            if (track.status == "tentative" and track.hits
                    and now - track.hits[0] + 1e-9 >= cfg.confirm_s
                    and dets[index, 4] >= cfg.birth):
                candidates.append(track)
        # Count observed confirmed/candidate tracks, never predicted ghosts.
        visible = sum(t.status == "active" for t, _ in observations) + len(candidates)
        self.max_simultaneous = max(self.max_simultaneous, visible)
        ctx = ReentryContext(self.frame, now, self.fps, self.img_w, self.img_h, T.copy(), bool(blind),
                             frozenset(t.track_id for t in self.tracks if t.status == "active"))
        self._confirm([*candidates, *short_candidates] if cfg.birth_guard == "on" else candidates, ctx)
        if weak_candidates:
            self._confirm(weak_candidates, ctx, allow_birth=False)
            self.tracks.extend(t for t in weak_candidates if t.status == "active")
        if cfg.appearance_enabled:
            from .appearance import unit_feature
            for track, _ in observations:
                if (track.status == "active" and self._appearance_eligible(track)
                        and now - track.appearance_sampled >= cfg.appearance_sample_s):
                    feature = track.appearance_query
                    if feature is None:
                        if cfg.appearance_tiebreak is not None:
                            if hasattr(self.appearance, "defer"):
                                feature = self.appearance.defer(frame_bgr, track.appearance_box.copy())
                            else:
                                pixels, box = frame_bgr.copy(), track.appearance_box.copy()
                                feature = lambda pixels=pixels, box=box: self.appearance(pixels, box)
                        else:
                            feature = unit_feature(self.appearance(frame_bgr, track.appearance_box))
                    track.appearance_gallery.append(feature)
                    while len(track.appearance_gallery) > cfg.appearance_gallery_k:
                        track.appearance_gallery.popleft()
                    track.appearance_sampled = now
        output = []
        for track, observation in observations:
            if track.status != "active":
                continue
            if (cfg.birth_guard == "on" and not cfg.backfill and track.pending
                    and not (track.created == now or now - track.created + 1e-9 < cfg.confirm_s)):
                track.pending.clear()
            if track.pending and not cfg.realtime:
                output.extend(Track(track.track_id, t.frame, t.xyxy, t.conf) for t in track.pending)
                track.pending.clear()
            else:
                observation.track_id = track.track_id
                output.append(observation)
        if cfg.realtime:
            # Same evidence as legacy support, but no historical observations.
            # Reused IDs retain their support; missed/predicted frames add none.
            live_ids = {t.track_id for t in self.tracks if t.track_id is not None}
            self._output_support = {identity: state for identity, state in self._output_support.items()
                                    if identity in live_ids}
            confirmed = []
            for observation in output:
                state = self._output_support.setdefault(observation.track_id, [0, None])
                state[0] += 1
                if (state[0] >= cfg.output_min_support_frames
                        and state[0] / self.fps + 1e-9 >= cfg.output_min_support_s):
                    confirmed.append(observation)
            output = confirmed
        elif cfg.output_min_support_s:
            # Output-only confirmation: estimates never count, and suppressing
            # a short ID must not alter association, cardinality or re-entry.
            live_ids = {t.track_id for t in self.tracks if t.track_id is not None}
            self._output_support = {identity: state for identity, state in self._output_support.items()
                                    if identity in live_ids}
            released = []
            for observation in sorted(output, key=lambda t: (t.frame, t.track_id)):
                state = self._output_support.setdefault(observation.track_id, [0, []])
                if state[1] is None:
                    released.append(observation)
                    continue
                state[0] += 1
                state[1].append(observation)
                if state[0] / self.fps + 1e-9 >= cfg.output_min_support_s:
                    released.extend(state[1])
                    state[1] = None
            output = released
        return sorted(output, key=lambda t: (t.frame, t.track_id))
