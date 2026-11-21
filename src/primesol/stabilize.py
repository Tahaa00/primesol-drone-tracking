"""Frame-to-frame camera motion estimation into stabilised sky coordinates.

Pure numpy + OpenCV implementation (no torch/ultralytics dependency) designed
to run at < 3 ms/frame on CPU at ~512 px long side.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import cv2
import numpy as np


class CameraMotion:
    """Estimate chained image -> sky (first frame) 2x3 affine transforms.

    Pipeline per frame:
      1. Grayscale + aspect-preserving downscale so long side <= ``max_side``.
      2. Mask out dilated detection boxes, run ``goodFeaturesToTrack`` +
         ``calcOpticalFlowPyrLK`` from previous frame, fit similarity transform
         with ``estimateAffinePartial2D`` (RANSAC), clamp scale to
         ``scale_bounds`` ([0.98, 1.02]), and validate inlier count, spatial
         coverage, and median reprojection residual.
      3. Fallback 1: ``cv2.phaseCorrelate`` (translation-only, mean-subtracted
         with Hanning window) when LK + RANSAC fails.
      4. Fallback 2: coast on the last measured camera translation velocity
         decayed toward zero and mark ``blind=True``.
    """

    def __init__(
        self,
        max_side: int = 512,
        max_corners: int = 150,
        quality_level: float = 0.01,
        min_distance: int = 18,
        lk_win_size: tuple[int, int] = (15, 15),
        lk_max_level: int = 3,
        max_lk_err: float = 20.0,
        ransac_reproj_threshold: float = 2.0,
        min_inliers: int = 12,
        min_inlier_ratio: float = 0.30,
        min_coverage_cells: int = 3,
        min_span_major: float = 0.20,
        min_span_minor: float = 0.05,
        max_residual: float = 1.5,
        scale_bounds: tuple[float, float] = (0.98, 1.02),
        raw_scale_bounds: tuple[float, float] = (0.80, 1.25),
        phase_min_response: float = 0.15,
        min_std: float = 1.5,
        min_grad_std: float = 0.20,
        blind_vel_decay: float = 0.85,
        box_dilate_frac: float = 0.25,
        box_dilate_min_px: int = 6,
        fps: float = 30.0,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        if not math.isfinite(blind_vel_decay) or not 0 <= blind_vel_decay <= 1:
            raise ValueError("blind_vel_decay must be in [0, 1]")
        self.fps = float(fps)
        self.max_side = int(max_side)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.lk_win_size = (int(lk_win_size[0]), int(lk_win_size[1]))
        self.lk_max_level = int(lk_max_level)
        self.max_lk_err = float(max_lk_err)
        self.ransac_reproj_threshold = float(ransac_reproj_threshold)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.min_coverage_cells = int(min_coverage_cells)
        self.min_span_major = float(min_span_major)
        self.min_span_minor = float(min_span_minor)
        self.max_residual = float(max_residual)
        self.scale_bounds = (float(scale_bounds[0]), float(scale_bounds[1]))
        self.raw_scale_bounds = (float(raw_scale_bounds[0]), float(raw_scale_bounds[1]))
        self.phase_min_response = float(phase_min_response)
        self.min_std = float(min_std)
        self.min_grad_std = float(min_grad_std)
        self.blind_vel_decay = float(blind_vel_decay)
        self.box_dilate_frac = float(box_dilate_frac)
        self.box_dilate_min_px = int(box_dilate_min_px)

        self._lk_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            20,
            0.03,
        )
        self.reset()

    def reset(self) -> None:
        """Reset chained transform and previous-frame state."""
        self._T = np.eye(3, dtype=np.float64)
        self._prev_gray: np.ndarray | None = None
        self._prev_std: float = 0.0
        self._prev_shape: tuple[int, int] | None = None
        self._prev_boxes_small: np.ndarray | None = None
        self._last_vel = np.zeros(2, dtype=np.float64)
        self._hann_cache: dict[tuple[int, int], np.ndarray] = {}

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int, int, float, float]:
        if frame_bgr.ndim == 2:
            gray = frame_bgr
        elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported frame shape: {frame_bgr.shape}")

        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)

        height, width = gray.shape[:2]
        long_side = max(height, width)
        if long_side > self.max_side:
            scale = self.max_side / float(long_side)
            small_w = max(1, int(round(width * scale)))
            small_h = max(1, int(round(height * scale)))
            gray_small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            sx = small_w / float(width)
            sy = small_h / float(height)
        else:
            gray_small = gray
            sx = 1.0
            sy = 1.0
        return gray_small, width, height, sx, sy

    def _dilated_small_boxes(
        self,
        det_boxes_xyxy: np.ndarray | Sequence[Sequence[float]] | None,
        sx: float,
        sy: float,
        small_w: int,
        small_h: int,
    ) -> np.ndarray | None:
        if det_boxes_xyxy is None:
            return None
        arr = np.asarray(det_boxes_xyxy, dtype=np.float64)
        if arr.size == 0:
            return None
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < 4:
            raise ValueError(f"Expected det_boxes_xyxy with >= 4 columns, got {arr.shape}")

        boxes = arr[:, :4]
        x1 = boxes[:, 0] * sx
        y1 = boxes[:, 1] * sy
        x2 = boxes[:, 2] * sx
        y2 = boxes[:, 3] * sy
        bw = np.maximum(0.0, x2 - x1)
        bh = np.maximum(0.0, y2 - y1)
        frame_area = float(small_w * small_h)
        # Ignore malformed or giant false-positive boxes (>25% of frame area).
        valid = np.isfinite(x1) & np.isfinite(y1) & np.isfinite(x2) & np.isfinite(y2)
        valid &= (bw > 0.0) & (bh > 0.0) & ((bw * bh) <= 0.25 * frame_area)
        if not np.any(valid):
            return None

        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        bw, bh = bw[valid], bh[valid]
        pad = np.maximum(float(self.box_dilate_min_px), self.box_dilate_frac * np.maximum(bw, bh))
        dx1 = np.clip(np.floor(x1 - pad).astype(np.int32), 0, small_w)
        dy1 = np.clip(np.floor(y1 - pad).astype(np.int32), 0, small_h)
        dx2 = np.clip(np.ceil(x2 + pad).astype(np.int32), 0, small_w)
        dy2 = np.clip(np.ceil(y2 + pad).astype(np.int32), 0, small_h)
        keep = (dx2 > dx1) & (dy2 > dy1)
        if not np.any(keep):
            return None
        return np.stack([dx1[keep], dy1[keep], dx2[keep], dy2[keep]], axis=1)

    @staticmethod
    def _build_feature_mask(
        small_h: int,
        small_w: int,
        prev_boxes: np.ndarray | None,
        curr_boxes: np.ndarray | None,
    ) -> np.ndarray | None:
        if prev_boxes is None and curr_boxes is None:
            return None
        mask = np.full((small_h, small_w), 255, dtype=np.uint8)
        for boxes in (prev_boxes, curr_boxes):
            if boxes is None:
                continue
            for x1, y1, x2, y2 in boxes:
                mask[y1:y2, x1:x2] = 0
        # Guard against masking almost the entire image.
        if cv2.countNonZero(mask) < int(0.20 * small_h * small_w):
            return None
        return mask

    @staticmethod
    def _filter_points_outside_boxes(pts: np.ndarray, boxes: np.ndarray | None) -> np.ndarray:
        keep = np.ones(len(pts), dtype=bool)
        if boxes is None or len(pts) == 0:
            return keep
        px = pts[:, 0]
        py = pts[:, 1]
        for x1, y1, x2, y2 in boxes:
            inside = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)
            keep &= ~inside
        return keep

    def _estimate_lk_ransac(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_boxes: np.ndarray | None,
        curr_boxes: np.ndarray | None,
    ) -> np.ndarray | None:
        small_h, small_w = curr_gray.shape[:2]
        mask = self._build_feature_mask(small_h, small_w, prev_boxes, curr_boxes)
        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=3,
        )
        if pts_prev is None or len(pts_prev) < self.min_inliers:
            return None

        pts_curr, status, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts_prev,
            None,
            winSize=self.lk_win_size,
            maxLevel=self.lk_max_level,
            criteria=self._lk_criteria,
        )
        if pts_curr is None or status is None or err is None:
            return None

        p0 = pts_prev.reshape(-1, 2)
        p1 = pts_curr.reshape(-1, 2)
        ok = (status.ravel() == 1) & (err.ravel() < self.max_lk_err)
        ok &= np.isfinite(p1[:, 0]) & np.isfinite(p1[:, 1])
        ok &= (p1[:, 0] >= 0.0) & (p1[:, 0] < small_w) & (p1[:, 1] >= 0.0) & (p1[:, 1] < small_h)
        if curr_boxes is not None:
            ok &= self._filter_points_outside_boxes(p1, curr_boxes)

        n_tracked = int(np.count_nonzero(ok))
        if n_tracked < self.min_inliers:
            return None

        p0_ok = p0[ok]
        p1_ok = p1[ok]

        M, inliers = cv2.estimateAffinePartial2D(
            p1_ok,
            p0_ok,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_threshold,
            maxIters=500,
            confidence=0.99,
            refineIters=10,
        )
        if M is None or inliers is None or not np.all(np.isfinite(M)):
            return None

        inl_mask = inliers.ravel().astype(bool)
        n_inliers = int(np.count_nonzero(inl_mask))
        if n_inliers < self.min_inliers:
            return None
        if (n_inliers / float(n_tracked)) < self.min_inlier_ratio:
            return None

        scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
        if not (self.raw_scale_bounds[0] <= scale <= self.raw_scale_bounds[1]):
            return None

        inl_curr = p1_ok[inl_mask]
        inl_prev = p0_ok[inl_mask]

        # Spatial coverage check on a 4x4 grid + normalized x/y span.
        gx = np.clip((inl_curr[:, 0] * (4.0 / small_w)).astype(np.int32), 0, 3)
        gy = np.clip((inl_curr[:, 1] * (4.0 / small_h)).astype(np.int32), 0, 3)
        occupied = int(np.count_nonzero(np.bincount(gy * 4 + gx, minlength=16)))
        span_x = float(inl_curr[:, 0].max() - inl_curr[:, 0].min()) / float(small_w)
        span_y = float(inl_curr[:, 1].max() - inl_curr[:, 1].min()) / float(small_h)
        if (
            occupied < self.min_coverage_cells
            or max(span_x, span_y) < self.min_span_major
            or min(span_x, span_y) < self.min_span_minor
        ):
            return None

        # Reprojection residual check on inliers for the fitted similarity model.
        M_out = M.astype(np.float64, copy=True)
        pred_prev = inl_curr @ M_out[:, :2].T + M_out[:, 2]
        residuals = np.linalg.norm(pred_prev - inl_prev, axis=1)
        if float(np.median(residuals)) > self.max_residual:
            return None

        # Clamp scale to [0.98, 1.02], keeping translation aligned at the inlier centroid.
        lo, hi = self.scale_bounds
        if scale < lo or scale > hi:
            clamped = min(max(scale, lo), hi)
            A_new = M_out[:, :2] * (clamped / scale)
            c_curr = inl_curr.mean(axis=0)
            c_prev = inl_prev.mean(axis=0)
            M_out[:, :2] = A_new
            M_out[:, 2] = c_prev - A_new @ c_curr

        return M_out

    def _hann_window(self, small_w: int, small_h: int) -> np.ndarray:
        key = (small_w, small_h)
        win = self._hann_cache.get(key)
        if win is None:
            win = cv2.createHanningWindow(key, cv2.CV_32F)
            self._hann_cache[key] = win
        return win

    def _estimate_phase_correlate(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_boxes: np.ndarray | None = None,
        curr_boxes: np.ndarray | None = None,
    ) -> np.ndarray | None:
        prev_f = prev_gray.astype(np.float32)
        curr_f = curr_gray.astype(np.float32)
        small_h, small_w = curr_gray.shape[:2]
        mask = self._build_feature_mask(small_h, small_w, prev_boxes, curr_boxes)
        if mask is None and (prev_boxes is not None or curr_boxes is not None):
            return None  # Insufficient unmasked background; never use the drones.
        valid = mask != 0 if mask is not None else np.ones(curr_gray.shape, dtype=bool)
        prev_f -= float(prev_f[valid].mean())
        curr_f -= float(curr_f[valid].mean())
        # Use a shared mask so moving box boundaries cannot become a shift cue.
        prev_f[~valid] = 0
        curr_f[~valid] = 0

        if float(prev_f.std()) < self.min_std or float(curr_f.std()) < self.min_std:
            return None

        # Require 2D texture so a pure 1D linear gradient does not spoof a zero-shift peak.
        dx_std = float(np.diff(curr_f, axis=1).std()) if curr_f.shape[1] > 1 else 0.0
        dy_std = float(np.diff(curr_f, axis=0).std()) if curr_f.shape[0] > 1 else 0.0
        if dx_std < self.min_grad_std or dy_std < self.min_grad_std:
            return None

        small_h, small_w = curr_gray.shape[:2]
        (pc_dx, pc_dy), response = cv2.phaseCorrelate(
            prev_f, curr_f, window=self._hann_window(small_w, small_h)
        )
        if not (math.isfinite(pc_dx) and math.isfinite(pc_dy) and math.isfinite(response)):
            return None
        if response < self.phase_min_response:
            return None

        # phaseCorrelate(prev, curr) returns shift of curr relative to prev (+dx, +dy),
        # so curr -> prev translation is (-pc_dx, -pc_dy).
        return np.array(
            [[1.0, 0.0, -float(pc_dx)], [0.0, 1.0, -float(pc_dy)]],
            dtype=np.float64,
        )

    @staticmethod
    def _to_full_homog(M_small: np.ndarray, sx: float, sy: float) -> np.ndarray:
        M_full = np.eye(3, dtype=np.float64)
        M_full[0, 0] = M_small[0, 0]
        M_full[0, 1] = M_small[0, 1] * (sy / sx)
        M_full[0, 2] = M_small[0, 2] / sx
        M_full[1, 0] = M_small[1, 0] * (sx / sy)
        M_full[1, 1] = M_small[1, 1]
        M_full[1, 2] = M_small[1, 2] / sy
        return M_full

    @staticmethod
    def _center_step_velocity(M_full: np.ndarray, width: int, height: int) -> np.ndarray:
        cx = width * 0.5
        cy = height * 0.5
        vx = M_full[0, 0] * cx + M_full[0, 1] * cy + M_full[0, 2] - cx
        vy = M_full[1, 0] * cx + M_full[1, 1] * cy + M_full[1, 2] - cy
        return np.array([vx, vy], dtype=np.float64)

    def update(
        self,
        frame_bgr: np.ndarray,
        det_boxes_xyxy: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> tuple[np.ndarray, bool, float]:
        """Update camera motion with a new BGR frame.

        Args:
            frame_bgr: Current image frame (BGR uint8, or grayscale).
            det_boxes_xyxy: Optional (N, 4) detection boxes in full-res image px
                to mask out so foreground drones do not bias camera motion.

        Returns:
            ``(T_img2sky, blind, ms)`` where ``T_img2sky`` is a (2, 3) float64
            chained image -> first-frame transform in full-res image pixels,
            ``blind`` is True when both optical flow and phase correlation failed,
            and ``ms`` is the elapsed wall time in milliseconds.
        """
        t0 = time.perf_counter()
        curr_gray, width, height, sx, sy = self._preprocess(frame_bgr)
        small_h, small_w = curr_gray.shape[:2]
        curr_boxes = self._dilated_small_boxes(det_boxes_xyxy, sx, sy, small_w, small_h)
        _, std_arr = cv2.meanStdDev(curr_gray)
        curr_std = float(std_arr[0, 0])

        if self._prev_gray is None or self._prev_shape != (height, width):
            self._prev_gray = curr_gray
            self._prev_std = curr_std
            self._prev_shape = (height, width)
            self._prev_boxes_small = curr_boxes
            ms = (time.perf_counter() - t0) * 1000.0
            return self._T[:2, :].copy(), False, ms

        M_small: np.ndarray | None = None
        if self._prev_std >= self.min_std and curr_std >= self.min_std:
            M_small = self._estimate_lk_ransac(
                self._prev_gray, curr_gray, self._prev_boxes_small, curr_boxes
            )
            if M_small is None:
                M_small = self._estimate_phase_correlate(
                    self._prev_gray, curr_gray, self._prev_boxes_small, curr_boxes
                )

        if M_small is not None:
            M_full = self._to_full_homog(M_small, sx, sy)
            self._last_vel = self._center_step_velocity(M_full, width, height)
            blind = False
        else:
            # The configured decay is per 1/30 second. Integrate its exponential
            # over this frame interval, calibrated to the original 30-fps step,
            # so both velocity decay and blind displacement use physical time.
            decay = self.blind_vel_decay ** (30.0 / self.fps)
            if self.blind_vel_decay == 1:
                displacement_factor = 1.0
            else:
                displacement_factor = (self.blind_vel_decay * (1 - decay)
                                       / (1 - self.blind_vel_decay) * self.fps / 30.0)
            M_full = np.eye(3, dtype=np.float64)
            M_full[:2, 2] = self._last_vel * displacement_factor
            self._last_vel = self._last_vel * decay
            blind = True

        self._T = self._T @ M_full
        self._prev_gray = curr_gray
        self._prev_std = curr_std
        self._prev_boxes_small = curr_boxes

        ms = (time.perf_counter() - t0) * 1000.0
        return self._T[:2, :].copy(), blind, ms
