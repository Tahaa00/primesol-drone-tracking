"""Tests for CameraMotion (src/primesol/stabilize.py) and cache_detections.py contract."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from primesol.stabilize import CameraMotion


def _load_cache_module():
    spec = importlib.util.spec_from_file_location(
        "cache_detections", ROOT / "scripts" / "cache_detections.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_textured_canvas(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Create a rich multi-scale textured BGR image (larger canvas for clean cropping)."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(20, 235, (height // 16, width // 16, 3), dtype=np.uint8)
    medium = rng.integers(20, 235, (height // 4, width // 4, 3), dtype=np.uint8)
    img = (
        0.55 * cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        + 0.45 * cv2.resize(medium, (width, height), interpolation=cv2.INTER_CUBIC)
    )
    # Add crisp high-contrast corner landmarks across the canvas.
    for _ in range(120):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(20, height - 20))
        r = int(rng.integers(6, 24))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), color, -1)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.7)


def _crop_shifted(canvas: np.ndarray, width: int, height: int, dx: float, dy: float) -> np.ndarray:
    """Extract a (height, width) view whose content is shifted by (+dx, +dy) px.

    A landmark at (x0, y0) in the dx=0, dy=0 crop appears at (x0 + dx, y0 + dy).
    """
    margin_x = (canvas.shape[1] - width) // 2
    margin_y = (canvas.shape[0] - height) // 2
    M = np.array(
        [[1.0, 0.0, dx - margin_x], [0.0, 1.0, dy - margin_y]],
        dtype=np.float32,
    )
    return cv2.warpAffine(canvas, M, (width, height), flags=cv2.INTER_LINEAR)


def _apply_affine(T: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    return pts_xy @ T[:, :2].T + T[:, 2]


@pytest.mark.parametrize(
    "width,height,dx,dy",
    [
        (1920, 1080, 15.0, -9.0),
        (1920, 1080, -24.0, 13.5),
        (1920, 1080, -60.0, 32.0),  # large pan (no fixed px cutoff)
        (1920, 1200, 18.0, 11.0),
        (384, 256, -7.5, 5.25),  # smaller than 512 (no downscale)
    ],
)
def test_known_shift_recovered_within_1px(width: int, height: int, dx: float, dy: float):
    canvas = _make_textured_canvas(width + 300, height + 300, seed=7)
    img0 = _crop_shifted(canvas, width, height, 0.0, 0.0)
    img1 = _crop_shifted(canvas, width, height, dx, dy)

    cm = CameraMotion()
    T0, blind0, ms0 = cm.update(img0)
    assert T0.shape == (2, 3)
    assert T0.dtype == np.float64
    assert blind0 is False
    assert ms0 >= 0.0
    np.testing.assert_allclose(T0, np.eye(2, 3), atol=1e-9)

    T1, blind1, ms1 = cm.update(img1)
    assert T1.shape == (2, 3)
    assert blind1 is False
    assert ms1 >= 0.0

    # Check interior points map back to their frame-0 sky positions within 1 px.
    pts0 = np.array(
        [
            [width * 0.25, height * 0.25],
            [width * 0.50, height * 0.50],
            [width * 0.75, height * 0.75],
            [width * 0.30, height * 0.70],
        ],
        dtype=np.float64,
    )
    pts1 = pts0 + np.array([dx, dy], dtype=np.float64)
    recovered = _apply_affine(T1, pts1)
    max_err = float(np.max(np.linalg.norm(recovered - pts0, axis=1)))
    assert max_err < 1.0, f"max_err={max_err:.3f} px for shift ({dx}, {dy})"


def test_rotation_and_shift_recovered_within_1px():
    width, height = 1280, 720
    img0 = _make_textured_canvas(width, height, seed=71)
    # Apply 2 deg rotation around image center + translation (+10, -6).
    M_fwd = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), 2.0, 1.0)
    M_fwd[0, 2] += 10.0
    M_fwd[1, 2] -= 6.0
    img1 = cv2.warpAffine(img0, M_fwd, (width, height), borderMode=cv2.BORDER_REFLECT)

    cm = CameraMotion()
    cm.update(img0)
    T1, blind1, _ = cm.update(img1)
    assert blind1 is False

    pts0 = np.array(
        [[300.0, 200.0], [640.0, 360.0], [950.0, 520.0], [420.0, 550.0]],
        dtype=np.float64,
    )
    pts1 = _apply_affine(M_fwd, pts0)
    recovered = _apply_affine(T1, pts1)
    max_err = float(np.max(np.linalg.norm(recovered - pts0, axis=1)))
    assert max_err < 1.0, f"max_err={max_err:.3f} px"


def test_discover_sources_direct_video_files(tmp_path):
    mod = _load_cache_module()
    for name in ("clip_b.avi", "clip_a.mp4", "preview_clip.mp4", "notes.txt"):
        (tmp_path / name).touch()
    discovered = mod.discover_sources(tmp_path)
    assert [(n, p.name, k) for n, p, k in discovered] == [
        ("clip_a", "clip_a.mp4", "video"),
        ("clip_b", "clip_b.avi", "video"),
    ]


def test_multiframe_chaining():
    width, height = 1280, 720
    canvas = _make_textured_canvas(width + 400, height + 400, seed=11)
    step_dx, step_dy = -14.0, 6.0

    cm = CameraMotion()
    center0 = np.array([[width * 0.5, height * 0.5]], dtype=np.float64)
    for k in range(6):
        frame = _crop_shifted(canvas, width, height, k * step_dx, k * step_dy)
        T, blind, _ = cm.update(frame)
        assert blind is False
        pt_k = center0 + np.array([[k * step_dx, k * step_dy]])
        sky_pt = _apply_affine(T, pt_k)
        err = float(np.linalg.norm(sky_pt - center0))
        assert err < 1.5, f"frame {k}: chained err={err:.3f} px"


def test_detection_mask_ignores_moving_foreground():
    width, height = 1280, 720
    canvas = _make_textured_canvas(width + 200, height + 200, seed=19)
    bg_dx, bg_dy = 12.0, -7.0
    img0 = _crop_shifted(canvas, width, height, 0.0, 0.0)
    img1 = _crop_shifted(canvas, width, height, bg_dx, bg_dy)

    # Paste a high-contrast moving patch inside a known box shifting strongly the wrong way.
    rng = np.random.default_rng(123)
    patch = rng.integers(0, 255, (140, 140, 3), dtype=np.uint8)
    box0 = np.array([[300, 200, 440, 340]], dtype=np.float64)
    box1 = np.array([[220, 260, 360, 400]], dtype=np.float64)
    img0[200:340, 300:440] = patch
    img1[260:400, 220:360] = patch

    cm = CameraMotion()
    cm.update(img0, det_boxes_xyxy=box0)
    T1, blind1, _ = cm.update(img1, det_boxes_xyxy=box1)
    assert blind1 is False

    pt0 = np.array([[width * 0.6, height * 0.5]])
    recovered = _apply_affine(T1, pt0 + np.array([[bg_dx, bg_dy]]))
    assert float(np.linalg.norm(recovered - pt0)) < 1.0


def test_scale_clamped_to_bounds():
    width, height = 1280, 720
    img0 = _make_textured_canvas(width, height, seed=29)
    # Zoom in by 1.06x around center -> curr->prev scale is ~0.943, must clamp to 0.98.
    M_zoom = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), 0.0, 1.06)
    img1 = cv2.warpAffine(img0, M_zoom, (width, height), borderMode=cv2.BORDER_REFLECT)

    cm = CameraMotion(scale_bounds=(0.98, 1.02))
    cm.update(img0)
    T1, blind1, _ = cm.update(img1)
    assert blind1 is False
    scale = math.hypot(float(T1[0, 0]), float(T1[1, 0]))
    assert 0.98 - 1e-6 <= scale <= 1.02 + 1e-6


def test_poor_spatial_coverage_rejected_by_lk():
    width, height = 640, 480
    # Flat image with texture ONLY in a tiny 50x50 corner block (1 cell of 4x4 grid).
    rng = np.random.default_rng(5)
    img0 = np.full((height, width, 3), 120, dtype=np.uint8)
    img1 = np.full((height, width, 3), 120, dtype=np.uint8)
    patch = rng.integers(0, 255, (50, 50, 3), dtype=np.uint8)
    img0[10:60, 10:60] = patch
    img1[14:64, 16:66] = patch

    cm = CameraMotion()
    g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    assert cm._estimate_lk_ransac(g0, g1, None, None) is None


def test_phase_correlate_fallback_recovers_smooth_clouds():
    width, height = 1024, 576
    rng = np.random.default_rng(31)
    # Smooth low-frequency clouds (few sharp corners; force LK skip via high min_inliers).
    low = rng.normal(128, 35, (28, 50)).astype(np.float32)
    clouds = np.clip(cv2.resize(low, (width + 120, height + 120), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
    clouds_bgr = cv2.cvtColor(clouds, cv2.COLOR_GRAY2BGR)

    dx, dy = 14.0, -10.0
    img0 = _crop_shifted(clouds_bgr, width, height, 0.0, 0.0)
    img1 = _crop_shifted(clouds_bgr, width, height, dx, dy)

    # Set min_inliers impossibly high to ensure Fallback 1 (phaseCorrelate) executes.
    cm = CameraMotion(min_inliers=10_000)
    cm.update(img0)
    T1, blind1, _ = cm.update(img1)
    assert blind1 is False
    pt0 = np.array([[width * 0.5, height * 0.5]])
    recovered = _apply_affine(T1, pt0 + np.array([[dx, dy]]))
    assert float(np.linalg.norm(recovered - pt0)) < 1.5


def test_plain_flat_image_is_blind_without_crash():
    flat = np.full((1080, 1920, 3), 180, dtype=np.uint8)
    cm = CameraMotion()
    T0, blind0, ms0 = cm.update(flat)
    assert blind0 is False
    assert ms0 >= 0.0
    np.testing.assert_allclose(T0, np.eye(2, 3))

    for _ in range(4):
        T, blind, ms = cm.update(flat)
        assert blind is True
        assert ms >= 0.0
        assert np.all(np.isfinite(T))
        np.testing.assert_allclose(T, np.eye(2, 3), atol=1e-9)


def test_blind_fallback_coasts_with_decaying_velocity():
    width, height = 960, 540
    canvas = _make_textured_canvas(width + 200, height + 200, seed=41)
    dx, dy = 16.0, -8.0

    cm = CameraMotion(blind_vel_decay=0.8)
    cm.update(_crop_shifted(canvas, width, height, 0.0, 0.0))
    T1, blind1, _ = cm.update(_crop_shifted(canvas, width, height, dx, dy))
    assert blind1 is False

    # Now feed plain sky frames: transform should continue moving in same direction, decaying.
    flat = np.full((height, width, 3), 200, dtype=np.uint8)
    prev_t = T1[:, 2].copy()
    step_norms = []
    for _ in range(3):
        T_blind, blind, _ = cm.update(flat)
        assert blind is True
        delta = T_blind[:, 2] - prev_t
        # Direction matches T1 translation (-dx, -dy)
        assert np.dot(delta, np.array([-dx, -dy])) > 0
        step_norms.append(float(np.linalg.norm(delta)))
        prev_t = T_blind[:, 2].copy()

    # Velocity decays geometrically by 0.8 each blind frame.
    assert step_norms[1] == pytest.approx(step_norms[0] * 0.8, rel=1e-5)
    assert step_norms[2] == pytest.approx(step_norms[1] * 0.8, rel=1e-5)


def test_cache_detections_contract_and_discovery(tmp_path):
    mod = _load_cache_module()

    # Build one standard video sequence folder + one image-sequence folder.
    seq_root = tmp_path / "dataset"
    vid_folder = seq_root / "seq_vid"
    vid_folder.mkdir(parents=True)
    video_path = vid_folder / "video.mp4"

    width, height, fps, n_frames = 320, 240, 25.0, 4
    canvas = _make_textured_canvas(width + 80, height + 80, seed=55)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(_crop_shifted(canvas, width, height, i * 4.0, -i * 2.0))
    writer.release()

    img_folder = seq_root / "seq_imgs" / "img1"
    img_folder.mkdir(parents=True)
    (seq_root / "seq_imgs" / "seqinfo.ini").write_text("[Sequence]\nframeRate=15\n")
    for i in range(3):
        cv2.imwrite(str(img_folder / f"{i + 1:06d}.png"), _crop_shifted(canvas, width, height, i * 3.0, 0.0))

    discovered = mod.discover_sources(seq_root)
    assert [(name, kind) for name, _, kind in discovered] == [
        ("seq_imgs", "images"),
        ("seq_vid", "video"),
    ]

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class FakeModel:
        def __init__(self, emit_dets: bool):
            self.emit_dets = emit_dets
            self.calls = 0

        def predict(self, frame, **kwargs):
            self.calls += 1
            if self.emit_dets and self.calls in (1, 3):
                class SizedBoxes:
                    xyxy = FakeTensor([[10, 20, 50, 60], [100, 80, 130, 110]])
                    conf = FakeTensor([0.9, 0.12])

                    def __len__(self):
                        return 2

                return [SimpleNamespace(boxes=SizedBoxes())]
            return [SimpleNamespace(boxes=None)]

    out_dir = tmp_path / "cache"
    summary_vid = mod.cache_sequence(
        "seq_vid", video_path, "video", FakeModel(emit_dets=True), out_dir, device="cpu"
    )
    summary_empty = mod.cache_sequence(
        "seq_imgs", img_folder, "images", FakeModel(emit_dets=False), out_dir, device="cpu"
    )

    expected_keys = {
        "frames",
        "boxes",
        "scores",
        "frame_index",
        "T",
        "blind",
        "width",
        "height",
        "n_frames",
        "fps",
        "stab_ms",
    }

    with np.load(summary_vid["out_path"]) as data:
        assert set(data.files) == expected_keys
        assert int(data["n_frames"]) == n_frames
        assert int(data["width"]) == width
        assert int(data["height"]) == height
        assert float(data["fps"]) == pytest.approx(fps, abs=0.5)
        np.testing.assert_array_equal(data["frames"], np.arange(1, n_frames + 1))
        assert np.issubdtype(data["frames"].dtype, np.integer)
        assert data["boxes"].shape == (4, 4)
        assert np.issubdtype(data["boxes"].dtype, np.floating)
        assert data["scores"].shape == (4,)
        assert np.issubdtype(data["scores"].dtype, np.floating)
        np.testing.assert_array_equal(data["frame_index"], [1, 1, 3, 3])
        assert np.issubdtype(data["frame_index"].dtype, np.integer)
        assert data["T"].shape == (n_frames, 2, 3)
        assert np.issubdtype(data["T"].dtype, np.floating)
        assert data["blind"].shape == (n_frames,)
        assert data["blind"].dtype == np.bool_
        assert data["stab_ms"].shape == (n_frames,)
        assert np.all(data["stab_ms"] >= 0.0)

    with np.load(summary_empty["out_path"]) as data:
        assert set(data.files) == expected_keys
        assert int(data["n_frames"]) == 3
        assert float(data["fps"]) == pytest.approx(15.0)
        assert data["boxes"].shape == (0, 4)
        assert data["scores"].shape == (0,)
        assert data["frame_index"].shape == (0,)
        assert data["T"].shape == (3, 2, 3)
        assert data["blind"].shape == (3,)


def test_phase_fallback_masks_drone_on_plain_sky():
    patch = np.random.default_rng(84).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    first = np.full((480, 640, 3), 128, dtype=np.uint8)
    second = first.copy()
    first[180:260, 250:350] = patch
    second[188:268, 265:365] = patch
    cm = CameraMotion()
    cm.update(first, [[250, 180, 350, 260]])
    T, blind, _ = cm.update(second, [[265, 188, 365, 268]])
    assert blind is True
    np.testing.assert_allclose(T, np.eye(2, 3), atol=1e-9)


def test_one_second_blind_displacement_independent_of_fps():
    canvas = _make_textured_canvas(840, 680, seed=71)
    flat = np.full((480, 640, 3), 128, dtype=np.uint8)
    displacements = []
    for fps in (15, 30, 60):
        cm = CameraMotion(fps=fps)
        cm.update(_crop_shifted(canvas, 640, 480, 0, 0))
        before, blind, _ = cm.update(_crop_shifted(canvas, 640, 480, 120 / fps, 0))
        assert not blind
        for _ in range(fps):
            after, blind, _ = cm.update(flat)
            assert blind
        displacements.append(abs(after[0, 2] - before[0, 2]))
    assert max(displacements) / min(displacements) < 1.10


@pytest.mark.parametrize("case", ["gap", "missing_first", "missing_tail", "size"])
def test_cache_rejects_invalid_image_sequences(tmp_path, case):
    mod = _load_cache_module()
    images = tmp_path / "img1"
    images.mkdir()
    numbers = [1, 3] if case == "gap" else [2, 3] if case == "missing_first" else [1, 2]
    if case == "missing_tail":
        (tmp_path / "seqinfo.ini").write_text("[Sequence]\nframeRate=15\nseqLength=3\n")
    for i, number in enumerate(numbers):
        height, width = (240, 320) if case == "size" and i else (120, 160)
        cv2.imwrite(str(images / f"{number:06d}.png"), np.full((height, width, 3), 128, np.uint8))
    model = SimpleNamespace(predict=lambda *args, **kwargs: [SimpleNamespace(boxes=None)])
    message = "dimensions" if case == "size" else "frame numbers|seqLength"
    with pytest.raises(ValueError, match=message):
        mod.cache_sequence("invalid", images, "images", model, tmp_path / "out", device="cpu")
    assert not (tmp_path / "out" / "invalid.npz").exists()


def test_cache_threads_sequence_fps_to_camera_motion(tmp_path, monkeypatch):
    mod = _load_cache_module()
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nframeRate=15\n")
    cv2.imwrite(str(tmp_path / "000001.png"), np.full((120, 160, 3), 128, np.uint8))
    observed_fps = []

    def camera_motion(*args, **kwargs):
        observed_fps.append(kwargs["fps"])
        return CameraMotion(*args, **kwargs)

    monkeypatch.setattr(mod, "CameraMotion", camera_motion)
    model = SimpleNamespace(predict=lambda *args, **kwargs: [SimpleNamespace(boxes=None)])
    summary = mod.cache_sequence("fps", tmp_path, "images", model, tmp_path / "out", device="cpu")
    assert observed_fps == [15.]
    assert summary["fps"] == 15.
