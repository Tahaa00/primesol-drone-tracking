"""Lost-target particle beliefs in stabilised sky pixels (NumPy only).

Negative information is established tracking theory, not a new invention:
Koch, Information Fusion 8(1), 2007, doi:10.1016/j.inffus.2005.09.002;
Moore et al., 2021, doi:10.3389/frobt.2021.744185. This is an engineering
adaptation, not a reproduction of either paper or a calibrated probability model.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CloudConfig:
    """Physical defaults; widths are last-seen sky-box widths (body lengths).

    n_ghosts: samples/cloud; mode_prior: dimensionless straight/turn/slow/hover
    probabilities; mode_switch_rate: Poisson refreshes/s; max_speed: widths/s.
    velocity_sigma: widths/s; accel_noise: widths/s**1.5 (velocity diffusion);
    turn_rate_sigma: rad/s; slow_speed_ratio: fraction of last velocity;
    slow_tau_s/hover_tau_s: velocity relaxation seconds; initial_sigma: widths.
    obs_sigma_k: widths; obs_sigma_floor_px: sky px; size_log_sigma: std of
    log(width ratio), dimensionless. sky_pd/tree_pd: detection probabilities
    per neg_tau_s seconds; det_lo: minimum detection score (dimensionless);
    neg_radius: max(detected width, lost width) in image px, multiplier.
    weight_floor: clamp threshold weight_floor/N before renormalisation;
    mass_floor: dimensionless survival floor; ess_ratio: fraction of N;
    jitter: widths after resampling; p_unsure/prior_new: dimensionless.
    max_step_s: maximum numerical integration interval, seconds (not frames).
    """

    n_ghosts: int = 256
    mode_prior: tuple[float, ...] = (0.4, 0.25, 0.2, 0.15)
    mode_switch_rate: float = 0.35
    max_speed: float = 40.0
    velocity_sigma: float = 2.0
    accel_noise: float = 1.5
    turn_rate_sigma: float = 0.9
    slow_speed_ratio: float = 0.35
    slow_tau_s: float = 0.5
    hover_tau_s: float = 0.2
    initial_sigma: float = 0.25
    obs_sigma_k: float = 0.6
    obs_sigma_floor_px: float = 2.0
    size_log_sigma: float = 0.35
    sky_pd: float = 0.8
    tree_pd: float = 0.2
    neg_tau_s: float = 0.25
    det_lo: float = 0.1
    neg_radius: float = 1.5
    weight_floor: float = 1e-4
    mass_floor: float = 0.02
    ess_ratio: float = 0.5
    jitter: float = 0.03
    p_unsure: float = 0.6
    prior_new: float = 1.0
    max_step_s: float = 0.1

    def __post_init__(self):
        if not isinstance(self.n_ghosts, int) or self.n_ghosts < 1:
            raise ValueError("n_ghosts must be a positive integer")
        prior = np.asarray(self.mode_prior, dtype=float)
        if prior.shape != (4,) or not np.isfinite(prior).all() or np.any(prior < 0) or not np.isclose(prior.sum(), 1):
            raise ValueError("mode_prior must contain four probabilities summing to one")
        positive = ("max_speed", "slow_tau_s", "hover_tau_s", "obs_sigma_floor_px",
                    "size_log_sigma", "neg_tau_s", "max_step_s")
        unit = ("sky_pd", "tree_pd", "det_lo", "weight_floor", "mass_floor", "ess_ratio", "p_unsure")
        for key, value in vars(self).items():
            if key in ("mode_prior", "n_ghosts"):
                continue
            if not np.isfinite(value) or value < 0 or (key in positive and value == 0):
                raise ValueError(f"invalid {key}")
            if key in unit and value > 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if self.weight_floor == 0 or self.mass_floor == 0:
            raise ValueError("weight and mass floors must be positive")


@dataclass
class _Cloud:
    xy: np.ndarray
    velocity: np.ndarray
    mode: np.ndarray
    omega: np.ndarray
    weights: np.ndarray
    target_velocity: np.ndarray
    width: float
    height: float
    t: float
    mass: float = 1.0


def _affine(T_img2sky):
    T = np.asarray(T_img2sky, dtype=float)
    if T.shape != (2, 3) or not np.isfinite(T).all():
        raise ValueError("T_img2sky must be a finite 2x3 affine")
    extension = np.eye(3)
    extension[:2] = T
    return T, np.linalg.inv(extension)[:2]


def _detections(dets, det_lo):
    """Image xyxy+score rows or Detection-like xyxy/conf objects -> cx,cy,w,h.

    Four-value rows are unscored xyxy boxes (score 1). Image coordinates only;
    candidates passed to likelihood/posterior instead use SKY cx,cy,w,h.
    """
    rows = []
    for det in (() if dets is None else dets):
        if hasattr(det, "xyxy"):
            box, score = det.xyxy, getattr(det, "conf", getattr(det, "score", 1.0))
        else:
            values = np.asarray(det, dtype=float).reshape(-1)
            if len(values) < 4:
                raise ValueError("detection rows need xyxy and optional score")
            box, score = values[:4], values[4] if len(values) > 4 else 1.0
        x1, y1, x2, y2 = np.asarray(box, dtype=float).reshape(4)
        if np.isfinite([x1, y1, x2, y2, score]).all() and score >= det_lo and x2 > x1 and y2 > y1:
            rows.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def _candidates(cands):
    a = np.asarray(cands, dtype=float)
    if a.size == 0:
        return a.reshape(0, 4)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all() or np.any(a[:, 2:] <= 0):
        raise ValueError("candidates must be finite (M,4) sky cx,cy,w,h with positive sizes")
    return a


class PossibilityCloud:
    """Particle clouds for lost IDs. Times are monotonic seconds, velocities px/s.

    fps supplies the nominal interval ``1/fps`` for callers; propagation always
    uses elapsed timestamps, including the first interval since start(). All
    likelihoods are densities in sky px; stabilisation normally preserves area.
    New-ID density follows the explicit image-area prior supplied by the caller.
    """

    def __init__(self, fps, img_w, img_h, cfg=None, seed=0):
        if not np.isfinite([fps, img_w, img_h]).all() or min(fps, img_w, img_h) <= 0:
            raise ValueError("fps and image dimensions must be positive")
        self.fps, self.dt = float(fps), 1.0 / fps
        self.img_w, self.img_h = int(img_w), int(img_h)
        self.cfg = cfg or CloudConfig()
        self.rng = np.random.default_rng(seed)
        self._clouds = {}

    def start(self, track_id, cx, cy, vx, vy, w, h, t):
        if not np.isfinite([cx, cy, vx, vy, w, h, t]).all() or min(w, h) <= 0:
            raise ValueError("start needs finite state and positive box dimensions")
        c, n = self.cfg, self.cfg.n_ghosts
        mode = self.rng.choice(4, size=n, p=c.mode_prior)
        scales = np.asarray([1.0, 1.0, c.slow_speed_ratio, 0.0])[mode]
        velocity = np.array([vx, vy]) * scales[:, None]
        velocity += self.rng.normal(size=(n, 2)) * w * c.velocity_sigma
        self._clip_speed(velocity, w)
        target_velocity = np.array([[vx, vy]], dtype=float) * c.slow_speed_ratio
        self._clip_speed(target_velocity, w)
        self._clouds[track_id] = _Cloud(
            np.array([cx, cy]) + self.rng.normal(size=(n, 2)) * c.initial_sigma * w,
            velocity, mode, self.rng.normal(0, c.turn_rate_sigma, n),
            np.full(n, 1.0 / n), target_velocity[0],
            float(w), float(h), float(t),
        )

    def drop(self, track_id):
        self._clouds.pop(track_id, None)

    def _clip_speed(self, velocity, width):
        speed = np.sqrt(np.square(velocity).sum(axis=1))
        velocity *= np.minimum(1.0, self.cfg.max_speed * width / np.maximum(speed, 1e-100))[:, None]

    def _propagate(self, cloud, dt):
        c, n = self.cfg, self.cfg.n_ghosts
        # Subdivide by a physical duration, never by the input video frame rate.
        steps = max(1, int(np.ceil(dt / c.max_step_s)))
        ds = dt / steps
        for _ in range(steps):
            switch = self.rng.random(n) < -np.expm1(-c.mode_switch_rate * ds)
            if switch.any():
                entering = switch & (cloud.mode != 1)
                cloud.mode[switch] = self.rng.choice(4, size=int(switch.sum()), p=c.mode_prior)
                entering &= cloud.mode == 1
                cloud.omega[entering] = self.rng.normal(0, c.turn_rate_sigma, int(entering.sum()))
            old = cloud.velocity.copy()
            angle = cloud.omega * ds * (cloud.mode == 1)
            co, si = np.cos(angle), np.sin(angle)
            cloud.velocity[:, 0] = old[:, 0] * co - old[:, 1] * si
            cloud.velocity[:, 1] = old[:, 0] * si + old[:, 1] * co
            slow, hover = cloud.mode == 2, cloud.mode == 3
            decay = np.exp(-ds * (slow / c.slow_tau_s + hover / c.hover_tau_s))
            target = slow[:, None] * cloud.target_velocity
            cloud.velocity = target + (cloud.velocity - target) * decay[:, None]
            # Integrated Brownian acceleration: correlated position/velocity
            # increments have Var(dx)=q*dt**3/3, Cov(dx,dv)=q*dt**2/2.
            z = self.rng.normal(size=(2, n, 2))
            dv = z[0] * (c.accel_noise * cloud.width * np.sqrt(ds))
            cloud.xy += (old + cloud.velocity) * (0.5 * ds)
            cloud.xy += ds * (0.5 * dv + z[1] * c.accel_noise * cloud.width * np.sqrt(ds / 12))
            cloud.velocity += dv
            self._clip_speed(cloud.velocity, cloud.width)

    def step(self, t, T_img2sky, blind, dets, pd_map=None):
        """Propagate, then weaken fully visible ghosts away from ANY detection.

        pd_map is a float grid of local detection probabilities in [0,1]. Lookup
        uses nearest grid-cell centres. For cached uint8 maps divide by 255 first.
        A repeated timestamp is a no-op; decreasing time is rejected.
        """
        if not np.isfinite(t) or any(t < cloud.t for cloud in self._clouds.values()):
            raise ValueError("timestamps must be finite and monotonic")
        inverse = None if blind else _affine(T_img2sky)[1]
        grid = None if pd_map is None else np.asarray(pd_map, dtype=float)
        if grid is not None and (grid.ndim != 2 or not grid.size or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1))):
            raise ValueError("pd_map must be a nonempty finite 2D grid in [0,1]")
        boxes = _detections(dets, self.cfg.det_lo) if not blind else np.empty((0, 4))
        for cloud in self._clouds.values():
            dt = t - cloud.t
            if dt == 0:
                continue
            if blind:
                self._propagate(cloud, dt)
            else:
                # Integrate visibility along the motion path too: a long frame
                # must not treat its end position as visible for the whole gap.
                steps = max(1, int(np.ceil(dt / self.cfg.max_step_s)))
                ds = dt / steps
                for _ in range(steps):
                    self._propagate(cloud, ds)
                    self._observe(cloud, ds, inverse, boxes, grid)
            cloud.t = float(t)

    def _observe(self, cloud, dt, inverse, boxes, grid):
        xy = cloud.xy @ inverse[:, :2].T + inverse[:, 2]
        # Axis-aligned extent of the entire sky box after inverse affine.
        width, height = np.abs(inverse[:, :2]) @ [cloud.width, cloud.height]
        visible = ((xy[:, 0] >= width / 2) & (xy[:, 0] <= self.img_w - width / 2)
                   & (xy[:, 1] >= height / 2) & (xy[:, 1] <= self.img_h - height / 2))
        if len(boxes):
            delta = xy[:, None, :] - boxes[None, :, :2]
            radius = self.cfg.neg_radius * np.maximum(width, boxes[:, 2])
            visible &= ~np.any(np.square(delta).sum(axis=2) <= radius**2, axis=1)
        if not visible.any():
            return
        if grid is None:
            pd = self.cfg.sky_pd
        else:
            gx = np.clip((xy[:, 0] / self.img_w * grid.shape[1]).astype(int), 0, grid.shape[1] - 1)
            gy = np.clip((xy[:, 1] / self.img_h * grid.shape[0]).astype(int), 0, grid.shape[0] - 1)
            pd = grid[gy, gx]
        factors = np.maximum(1e-300, np.exp(np.log1p(-np.minimum(pd, 1 - 1e-15)) * dt / self.cfg.neg_tau_s))
        weighted = cloud.weights * np.where(visible, factors, 1.0)
        evidence = max(float(weighted.sum()), np.finfo(float).tiny)
        cloud.mass = max(self.cfg.mass_floor, cloud.mass * min(evidence, 1.0))
        if np.any(weighted != cloud.weights):
            cloud.weights = weighted / evidence
        # Clamp only deficient particles; supported hypotheses keep their ratios.
        floor = self.cfg.weight_floor / self.cfg.n_ghosts
        if np.any(cloud.weights < floor):
            np.maximum(cloud.weights, floor, out=cloud.weights)
            cloud.weights /= cloud.weights.sum()
        if 1 / np.square(cloud.weights).sum() < self.cfg.ess_ratio * self.cfg.n_ghosts:
            self._resample(cloud)

    def _resample(self, cloud):
        n = self.cfg.n_ghosts
        cumulative = np.cumsum(cloud.weights)
        cumulative[-1] = 1.0
        indices = np.searchsorted(cumulative, (self.rng.random() + np.arange(n)) / n)
        for key in ("xy", "velocity", "mode", "omega"):
            setattr(cloud, key, getattr(cloud, key)[indices].copy())
        cloud.xy += self.rng.normal(size=(n, 2)) * self.cfg.jitter * cloud.width
        cloud.omega += self.rng.normal(size=n) * (0.1 * self.cfg.turn_rate_sigma)
        cloud.velocity += self.rng.normal(size=(n, 2)) * (0.5 * self.cfg.velocity_sigma * cloud.width)
        self._clip_speed(cloud.velocity, cloud.width)
        cloud.weights.fill(1.0 / n)

    def likelihood(self, cands):
        """(M,L) spatial Gaussian KDE times a dimensionless width penalty.

        The size penalty peaks at one for equal widths.
        """
        cands = _candidates(cands)
        clouds = list(self._clouds.values())
        if not clouds or not len(cands):
            return np.empty((len(cands), len(clouds)))
        xy = np.stack([c.xy for c in clouds])
        weights = np.stack([c.weights for c in clouds])
        widths = np.array([c.width for c in clouds])
        sigma = self.cfg.obs_sigma_k * widths + self.cfg.obs_sigma_floor_px
        dx = cands[:, None, None, 0] - xy[None, :, :, 0]
        dy = cands[:, None, None, 1] - xy[None, :, :, 1]
        with np.errstate(over="ignore", under="ignore"):
            spatial = np.exp(-0.5 * (dx * dx + dy * dy) / sigma[None, :, None]**2)
            spatial = (spatial * weights).sum(axis=2) / (2 * np.pi * sigma**2)
            logr = np.log(cands[:, None, 2]) - np.log(widths)
            size = np.exp(-0.5 * (logr / self.cfg.size_log_sigma)**2)
        return spatial * size

    def posterior(self, cands, prior_new=None):
        """Return IDs and (M,L+1) categorical probabilities, last column new.

        Lost priors are their masses (a common normalisation cancels with the
        new prior). Probabilities are model beliefs, not empirical calibration.
        """
        prior = self.cfg.prior_new if prior_new is None else float(prior_new)
        if not np.isfinite(prior) or prior < 0:
            raise ValueError("prior_new must be finite and nonnegative")
        likelihood = self.likelihood(cands)
        ids = self.ids()
        scores = np.empty((len(likelihood), len(ids) + 1))
        scores[:, :-1] = likelihood * np.array([self._clouds[i].mass for i in ids])
        scores[:, -1] = prior / (self.img_w * self.img_h)
        total = scores.sum(axis=1, keepdims=True)
        # With a zero new prior and no supported lost ID, choose new rather than
        # produce NaN. The caller explicitly receives a finite categorical row.
        empty = total[:, 0] <= 0
        scores[empty, -1] = 1.0
        total[empty] = 1.0
        return ids, scores / total

    def decide(self, cands):
        ids, probs = self.posterior(cands)
        labels = ids + ["new"]
        decisions = []
        for row in probs:
            best = int(np.argmax(row))
            p = float(row[best])
            decisions.append({"best": labels[best] if p >= self.cfg.p_unsure else "unsure",
                              "p": p, "probs": dict(zip(labels, map(float, row)))})
        return decisions

    def cost_matrix(self, cands):
        _, probs = self.posterior(cands)
        costs = -np.log(np.maximum(probs, np.finfo(float).tiny))
        return costs[:, :-1], costs[:, -1]

    def ids(self):
        return list(self._clouds)

    def mass(self, track_id):
        return self._clouds[track_id].mass

    def confidence(self, track_id):
        return self.mass(track_id)

    def get_ghosts(self, T_img2sky=None):
        inverse = None if T_img2sky is None else _affine(T_img2sky)[1]
        return {i: {"xy": c.xy.copy() if inverse is None else c.xy @ inverse[:, :2].T + inverse[:, 2],
                    "w": c.weights.copy(), "mass": c.mass} for i, c in self._clouds.items()}


def texture_pd_map(gray, grid=(18, 32), sky_pd=0.8, tree_pd=0.2,
                   low_texture=4.0, high_texture=16.0):
    """Float32 P_D grid (rows,cols), from fixed texture thresholds, no percentiles.

    Input intensities are in 8-bit grey levels [0,255], including float input.
    Cell texture is std of the 4-neighbour Laplacian (grey levels/pixel**2),
    area averaged into cells. <=4 means open sky, >=16 textured background;
    the ramp between them is linear. Defaults assume roughly 320px-wide input.
    These are engineering noise/contrast thresholds, not learned sky semantics:
    textured clouds/noise can resemble trees, and smooth occluders can resemble sky.
    """
    import cv2

    a = np.asarray(gray, dtype=np.float32)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or a.min() < 0 or a.max() > 255:
        raise ValueError("gray must be a finite 2D image in grey levels [0,255]")
    if len(grid) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in grid):
        raise ValueError("grid must contain positive rows and columns")
    if not np.isfinite([sky_pd, tree_pd, low_texture, high_texture]).all() or not 0 <= sky_pd <= 1 or not 0 <= tree_pd <= 1 or not 0 <= low_texture < high_texture:
        raise ValueError("invalid P_D or texture thresholds")
    lap = cv2.Laplacian(a, cv2.CV_32F, ksize=1)
    size = (grid[1], grid[0])
    mean = cv2.resize(lap, size, interpolation=cv2.INTER_AREA)
    mean_sq = cv2.resize(lap * lap, size, interpolation=cv2.INTER_AREA)
    texture = np.sqrt(np.maximum(0, mean_sq - mean * mean))
    ramp = np.clip((texture - low_texture) / (high_texture - low_texture), 0, 1)
    return (sky_pd + (tree_pd - sky_pd) * ramp).astype(np.float32)
