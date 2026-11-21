import numpy as np
import pytest

from synth.camera_fx import (
    _add_sensor_noise,
    apply_sensor,
    motion_blur_subframes,
    rolling_shutter,
    sample_camera_params,
)


def test_linear_sensor_noise_variance():
    rng = np.random.default_rng(2026)
    params = sample_camera_params(rng)
    shot, read = params["lam_shot"], params["lam_read"]
    assert shot > 0 and read > 0
    levels = np.array([0, 0.02, 0.18, 0.55, 0.95], dtype=np.float32)
    patches = np.broadcast_to(levels[:, None], (levels.size, 65_536))
    noisy = _add_sensor_noise(patches, shot, read, rng)
    np.testing.assert_allclose(noisy.var(axis=1), shot * levels + read, rtol=0.15)


def test_sharpening_makes_a_halo_around_dark_dot():
    rng = np.random.default_rng(1)
    frame = np.full((49, 49, 3), 0.85, dtype=np.float32)
    frame[22:27, 22:27] = 0.04
    params = dict(lam_shot=0, lam_read=0, psf_sigma=0.6, ev_bias=-1,
                  sharpen_radius=3, sharpen_amount=1.0)

    sharp = apply_sensor(frame, params, rng)
    soft = apply_sensor(frame, dict(params, sharpen_amount=0), rng)

    assert sharp.dtype == np.uint8
    assert sharp[24, 24, 0] < soft[24, 24, 0]
    sky = sharp[0, 0, 0]
    for ring_pixel in (sharp[24, 21, 0], sharp[24, 27, 0],
                       sharp[21, 24, 0], sharp[27, 24, 0]):
        assert ring_pixel > sky
    assert soft[24, 21, 0] < soft[0, 0, 0]


def test_zero_shutter_blur_is_identity():
    rgb = np.full((3, 4, 3), 0.75, dtype=np.float32)
    alpha = np.full((3, 4), 0.25, dtype=np.float32)
    frame = rgb, alpha
    samples = []

    def render(t):
        samples.append(t)
        return frame

    assert motion_blur_subframes(render, t0=1.25, shutter_s=0) is frame
    assert samples == [1.25]


def test_rolling_shutter_slants_moving_vertical_bar():
    height, width = 80, 96
    readout_ms, speed_px_s = 20, 2000
    x = np.arange(width, dtype=np.float32)

    def render(t):
        center = 16 + speed_px_s * t
        row = np.maximum(1 - np.abs(x - center) / 2, 0)
        return np.broadcast_to(row, (height, width))

    frame = rolling_shutter(render, height, readout_ms)
    centers = (frame @ x) / frame.sum(axis=1)
    slope, intercept = np.polyfit(np.arange(height), centers, 1)
    expected_angle = np.arctan(speed_px_s * readout_ms / (1000 * height))
    assert np.arctan(slope) == pytest.approx(expected_angle, abs=0.005)
    assert intercept == pytest.approx(16, abs=0.05)


def test_sampled_params_stay_in_documented_ranges_and_follow_the_seed():
    # Ranges from docs/research/synthetic-sims-and-games.md (phone camera table).
    rng = np.random.default_rng(5)
    for _ in range(2000):
        p = sample_camera_params(rng)
        assert 500 <= 1 / p["shutter_s"] <= 2000
        assert 5 <= p["readout_ms"] <= 30
        assert 50 <= p["iso"] <= 200
        assert 0.8 <= p["psf_sigma"] <= 1.5
        assert 1 <= p["sharpen_radius"] <= 3
        assert 0.3 <= p["sharpen_amount"] <= 1.0
        assert -2 <= p["ev_bias"] <= -1
        assert 23 <= p["crf"] <= 30
        assert p["lam_shot"] == pytest.approx(2.4e-3 * p["iso"] / 800)
        assert p["lam_read"] == pytest.approx(1.8e-5 * (p["iso"] / 800) ** 2)
    assert (sample_camera_params(np.random.default_rng(9))
            == sample_camera_params(np.random.default_rng(9)))


def test_apply_sensor_is_seeded_and_handles_odd_shapes():
    params = sample_camera_params(np.random.default_rng(3))
    frame = np.full((7, 5, 3), 0.9, dtype=np.float64)
    first = apply_sensor(frame, params, np.random.default_rng(4))
    again = apply_sensor(frame, params, np.random.default_rng(4))
    assert first.shape == (7, 5, 3) and first.dtype == np.uint8
    np.testing.assert_array_equal(first, again)
    assert apply_sensor(np.full((1, 1, 3), 0.5, np.float32), params,
                        np.random.default_rng(4)).shape == (1, 1, 3)
    with pytest.raises(ValueError):
        apply_sensor(np.zeros((7, 5), np.float32), params, np.random.default_rng(4))


def test_motion_blur_does_not_overflow_integer_renders():
    blurred = motion_blur_subframes(
        lambda t: np.full((2, 2, 3), 200, dtype=np.uint8), t0=0, shutter_s=0.01)
    np.testing.assert_allclose(blurred, 200)
