"""Synthetic physics, negative-information, probability and CPU-budget checks."""
from dataclasses import replace
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.cloud import CloudConfig, PossibilityCloud, texture_pd_map
from primesol.types import Detection

T = np.eye(2, 3)


def advance(cloud, seconds, fps=30, blind=False, transform=T, dets=(), pd_map=None):
    for t in np.r_[np.arange(1 / fps, seconds, 1 / fps), seconds]:
        cloud.step(float(t), transform, blind, dets, pd_map)


def spread(ghosts):
    xy, weight = ghosts["xy"], ghosts["w"]
    mean = (xy * weight[:, None]).sum(axis=0)
    return np.sqrt(((xy - mean)**2 * weight[:, None]).sum(axis=0))


def stationary(**kwargs):
    return replace(CloudConfig(), velocity_sigma=0, accel_noise=0,
                   turn_rate_sigma=0, mode_switch_rate=0, **kwargs)


def test_spread_in_seconds_is_independent_of_video_fps():
    results, masses, resamples = [], [], []
    for fps in (9.4, 18.25, 30):
        spreads, survival = [], []
        count = 0
        for seed in range(24):
            cloud = PossibilityCloud(fps, 1920, 1080, seed=seed)
            cloud.start(3, 1880, 540, 120, 0, 20, 12, 0)
            from unittest.mock import patch
            with patch.object(cloud, '_resample', wraps=cloud._resample) as resample:
                advance(cloud, 1, fps=fps, blind=False)
                count += resample.call_count
            spreads.append(spread(cloud.get_ghosts()[3]))
            survival.append(cloud.mass(3))
        results.append(np.mean(spreads, axis=0))
        masses.append(np.mean(survival))
        resamples.append(count)
    assert np.all(np.ptp(results, axis=0) / np.mean(results, axis=0) < 0.20)
    assert np.ptp(masses) / np.mean(masses) < 0.15
    assert all(n > 0 for n in resamples)
    assert all(0.02 < mass < 1 for mass in masses)
    assert np.all(results[0] > 20)


def test_exit_negative_information_and_right_edge_return():
    cloud, blind = [PossibilityCloud(30, 1920, 1080) for _ in range(2)]
    for c in (cloud, blind):
        c.start(3, 1910, 540, 80, 0, 20, 12, 0)
    advance(cloud, 2)
    advance(blind, 2, blind=True)
    g, b = cloud.get_ghosts()[3], blind.get_ghosts()[3]
    def inside(ghosts):
        xy = ghosts['xy']
        return (xy[:, 0] >= 10) & (xy[:, 0] <= 1910) & (xy[:, 1] >= 6) & (xy[:, 1] <= 1074)
    assert inside(g).any() and (~inside(g)).any()
    assert g['w'][inside(g)].sum() < b['w'][inside(b)].sum()
    assert cloud.cfg.mass_floor <= cloud.mass(3) < 1
    assert cloud.confidence(3) == cloud.mass(3)
    result = cloud.decide([[1910, 540, 20, 12]])[0]
    assert result['best'] == 3 and result['p'] > 0.8


def test_physically_unreachable_opposite_edge_is_new():
    c = PossibilityCloud(30, 1920, 1080)
    c.start(3, 1910, 540, 80, 0, 20, 12, 0)
    advance(c, 2)
    assert 1900 > c.cfg.max_speed * 20 * 2
    assert c.decide([[10, 540, 20, 12]])[0]["best"] == "new"


def test_two_exit_edges_compete_for_returning_candidate():
    c = PossibilityCloud(30, 1920, 1080)
    c.start(7, 10, 540, -80, 0, 20, 12, 0)
    c.start(9, 1910, 540, 80, 0, 20, 12, 0)
    advance(c, 2)
    result = c.decide([[1910, 540, 20, 12]])[0]
    assert result["best"] == 9
    assert result["probs"][9] > 0.8 and result["probs"][7] < 0.1


def test_blind_propagates_without_mass_change():
    c = PossibilityCloud(18.25, 1920, 1080)
    c.start(1, 960, 540, 60, 0, 20, 10, 0)
    before = c.get_ghosts()[1]["xy"]
    advance(c, 2, fps=18.25, blind=True)
    assert c.mass(1) == 1
    assert not np.array_equal(c.get_ghosts()[1]["xy"], before)


def test_noisy_velocity_stays_bounded_and_motion_scales_with_body_length():
    cfg = stationary(initial_sigma=0, mode_prior=(0, 0, 1, 0), max_speed=3, slow_speed_ratio=0.8)
    distances = []
    for width in (13, 60, 288):
        c = PossibilityCloud(30, 1920, 1200, cfg)
        c.start(1, 960, 600, 10000, 0, width, width / 2, 0)
        c.step(0.5, T, True, [])
        distance = c.get_ghosts()[1]["xy"][:, 0] - 960
        assert np.all(distance <= cfg.max_speed * width * 0.5 + 1e-9)
        distances.append(distance.mean() / width)
    np.testing.assert_allclose(distances, distances[0])


def test_camera_pan_exposes_previously_unseen_sky():
    static, pan = [PossibilityCloud(30, 1920, 1080) for _ in range(2)]
    for c in (static, pan):
        c.start(1, 2050, 540, 0, 0, 20, 10, 0)
    advance(static, 1)
    advance(pan, 1, transform=np.array([[1, 0, 200], [0, 1, 0]]))
    assert pan.mass(1) < static.mass(1) * 0.2


def test_any_credible_detection_protects_ghosts():
    clear, covered, low = [PossibilityCloud(30, 640, 480, stationary()) for _ in range(3)]
    for c in (clear, covered, low):
        c.start(4, 320, 240, 0, 0, 20, 10, 0)
    advance(clear, 0.5)
    advance(covered, 0.5, dets=[Detection(np.array([310, 235, 330, 245]), 0.1)])
    advance(low, 0.5, dets=[[310, 235, 330, 245, 0.099]])
    assert covered.mass(4) == 1
    assert clear.mass(4) < 0.1
    assert low.mass(4) == pytest.approx(clear.mass(4))


def test_size_aware_protection_radius():
    c = PossibilityCloud(30, 640, 480, stationary(initial_sigma=0))
    c.start(1, 320, 240, 0, 0, 40, 20, 0)
    # Small nearby detection: radius still uses the lost width (60 pixels).
    c.step(0.5, T, False, [[370, 235, 380, 245, 0.8]])
    assert c.mass(1) == 1


def test_texture_map_changes_negative_evidence():
    clouds = [PossibilityCloud(30, 640, 480, stationary()) for _ in range(3)]
    for c in clouds:
        c.start(1, 320, 240, 0, 0, 20, 10, 0)
    for c, pd in zip(clouds, (0.0, 0.2, 0.8)):
        c.step(0.25, T, False, [], np.full((18, 32), pd))
        assert c.mass(1) == pytest.approx(1 - pd)


@pytest.mark.parametrize("fps", [9.4, 18.25, 30])
def test_negative_information_uses_seconds(fps):
    c = PossibilityCloud(fps, 640, 480, stationary())
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    advance(c, 0.5, fps=fps)
    assert c.mass(1) == pytest.approx(0.2**2)


def test_mass_and_particle_floors_even_with_perfect_detection():
    c = PossibilityCloud(30, 640, 480, stationary())
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    c.step(2, T, False, [], np.ones((2, 2)))
    g = c.get_ghosts()[1]
    assert g["mass"] == c.cfg.mass_floor
    assert np.all(g["w"] >= c.cfg.weight_floor / c.cfg.n_ghosts)
    assert g["w"].sum() == pytest.approx(1)
    # A very long irregular gap must not underflow every particle to zero.
    c.step(100, T, False, [], np.ones((2, 2)))
    g = c.get_ghosts()[1]
    assert g["mass"] == c.cfg.mass_floor
    assert g["w"].sum() == pytest.approx(1)


def test_inside_margin_and_affine_projection():
    c = PossibilityCloud(30, 640, 480, stationary(initial_sigma=0))
    c.start(1, 5, 200, 0, 0, 20, 10, 0)
    c.step(0.25, T, False, [])  # Box crosses edge: no negative information.
    assert c.mass(1) == 1
    transform = np.array([[2, 0, -100], [0, 2, 0]])
    c.step(0.5, transform, False, [])
    assert c.mass(1) == pytest.approx(0.2)
    np.testing.assert_allclose(c.get_ghosts(transform)[1]["xy"], np.tile([52.5, 100], (256, 1)))


def test_size_continuity_and_uncertainty_decision():
    c = PossibilityCloud(30, 640, 480, stationary(initial_sigma=0))
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    good = c.likelihood([[320, 240, 20, 10]])[0, 0]
    assert c.likelihood([[320, 240, 100, 50]])[0, 0] < good * 0.001
    prior_new = good * 640 * 480
    ambiguous = PossibilityCloud(30, 640, 480, stationary(initial_sigma=0, prior_new=prior_new))
    ambiguous.start(1, 320, 240, 0, 0, 20, 10, 0)
    decision = ambiguous.decide([[320, 240, 20, 10]])[0]
    assert decision["best"] == "unsure"
    assert decision["p"] == pytest.approx(0.5)


def test_numeric_empty_and_new_prior_contracts():
    c = PossibilityCloud(30, 640, 480)
    assert c.ids() == [] and c.get_ghosts() == {}
    assert c.likelihood([]).shape == (0, 0)
    assert c.posterior([])[1].shape == (0, 1)
    assert c.cost_matrix([])[0].shape == (0, 0)
    np.testing.assert_array_equal(c.posterior([[1, 2, 3, 4]])[1], [[1]])
    np.testing.assert_array_equal(c.posterior([[1, 2, 3, 4]], prior_new=0)[1], [[1]])
    c.step(1, T, False, [])
    c.start(8, 320, 240, 1, 2, 20, 10, 1)
    assert c.posterior([])[1].shape == (0, 2)
    c.step(2.7, T, False, [])
    c.step(2.7, T, False, [])
    candidates = [[320, 240, 20, 10], [1e6, -1e6, 50, 25]]
    ids, p = c.posterior(candidates)
    assert ids == [8] and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    old, new = c.cost_matrix(candidates)
    assert np.isfinite(old).all() and np.isfinite(new).all()
    np.testing.assert_allclose(np.exp(-old), p[:, :-1], atol=1e-300)
    assert np.all(c.get_ghosts()[8]["w"] > 0)
    assert c.posterior(candidates, prior_new=4)[1][0, -1] > p[0, -1]
    c.drop(8)
    c.drop(8)
    assert c.decide(candidates)[0]["best"] == "new"


def test_irregular_timestamps_and_late_start():
    c = PossibilityCloud(30, 640, 480, stationary(initial_sigma=0))
    c.start(1, 320, 240, 0, 0, 20, 10, 1.1)
    for t in (1.117, 1.208, 1.35):
        c.step(t, T, False, [])
    assert c.mass(1) == pytest.approx(0.2)
    c.start(2, 320, 240, 0, 0, 20, 10, 1.35)
    c.step(1.6, T, False, [])
    assert c.mass(2) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        c.step(1.59, T, False, [])


def test_resampling_jitters_and_preserves_positive_normalized_weights():
    cfg = stationary(initial_sigma=2, ess_ratio=1)
    c = PossibilityCloud(30, 640, 480, cfg)
    c.start(1, 630, 240, 0, 0, 20, 10, 0)
    before = c.get_ghosts()[1]["xy"]
    c.step(0.25, T, False, [])
    g = c.get_ghosts()[1]
    assert np.unique(g["w"]).size == 1  # ESS triggered systematic resampling.
    assert not np.array_equal(before, g["xy"])
    assert np.all(g["w"] > 0) and g["w"].sum() == pytest.approx(1)
    # The rendering API returns copies, so a UI cannot corrupt the filter.
    g["w"].fill(0)
    assert c.get_ghosts()[1]["w"].sum() == pytest.approx(1)


@pytest.mark.parametrize("kwargs", [{"n_ghosts": 0}, {"neg_tau_s": 0}, {"sky_pd": 2}, {"mode_prior": (1, 1, 1, 1)}, {"weight_floor": 0}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CloudConfig(**kwargs)


def test_invalid_inputs_fail_explicitly():
    with pytest.raises(ValueError):
        PossibilityCloud(0, 640, 480)
    c = PossibilityCloud(30, 640, 480)
    with pytest.raises(ValueError):
        c.start(1, 1, 2, 3, 4, 0, 10, 0)
    with pytest.raises(ValueError):
        c.posterior([[0, 0, -1, 1]])
    with pytest.raises(ValueError):
        c.posterior([], prior_new=-1)
    with pytest.raises(ValueError):
        c.step(0, T, False, [], [[255]])


def test_texture_physical_thresholds_and_grid():
    flat = np.full((180, 320), 128, np.uint8)
    textured = ((np.indices(flat.shape).sum(axis=0) % 2) * 255).astype(np.uint8)
    assert texture_pd_map(flat).dtype == np.float32
    assert texture_pd_map(flat).shape == (18, 32)
    np.testing.assert_allclose(texture_pd_map(flat), 0.8)
    np.testing.assert_allclose(texture_pd_map(textured), 0.2)
    mixed = flat.copy()
    mixed[:, 160:] = textured[:, 160:]
    pd = texture_pd_map(mixed)
    np.testing.assert_allclose(pd[:, :14], 0.8)
    np.testing.assert_allclose(pd[:, 18:], 0.2)
    assert texture_pd_map(flat, (9, 16), 0.9, 0.1).shape == (9, 16)
    with pytest.raises(ValueError):
        texture_pd_map(flat, high_texture=1, low_texture=4)


def test_cache_script_with_synthetic_decoded_frames(tmp_path, monkeypatch):
    import cv2

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/cache_pd_maps.py"))

    class Capture:
        def __init__(self, _):
            self.frames = iter([np.zeros((120, 192, 3), np.uint8)] * 3)
            self.released = False

        def isOpened(self):
            return True

        def get(self, _):
            return 9.4

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    out = tmp_path / "clip_pd.npz"
    n, map_ms, total_ms = module["cache_video"](Path("synthetic.mp4"), out)
    with np.load(out) as saved:
        assert saved["maps"].shape == (3, 18, 32)
        assert saved["maps"].dtype == np.uint8
        assert saved["fps"] == pytest.approx(9.4)
        np.testing.assert_allclose(saved["maps"] / 255, 0.8)
    assert n == 3 and total_ms >= map_ms > 0


def test_timing_step_posterior_and_texture(capsys):
    c = PossibilityCloud(30, 1920, 1080)
    for i in range(10):
        c.start(i, 200 + 150 * i, 540, 60, 0, 20, 12, 0)
    cands = np.array([[200 + 150 * i, 540, 20, 12] for i in range(10)])
    dets = np.column_stack((cands[:, :2] - cands[:, 2:] / 2,
                            cands[:, :2] + cands[:, 2:] / 2, np.full(10, 0.8)))
    gray = np.random.default_rng(0).integers(0, 256, (180, 320), dtype=np.uint8)
    for j in range(10):
        c.step((j + 1) / 30, T, False, [])
        c.posterior(cands)
        texture_pd_map(gray)
    step_s = posterior_s = texture_s = 0.0
    for j in range(200):
        start = perf_counter()
        c.step((j + 11) / 30, T, False, dets, pd_map=np.full((18, 32), 0.8))
        middle = perf_counter()
        c.posterior(cands)
        end = perf_counter()
        texture_pd_map(gray)
        step_s += middle - start
        posterior_s += end - middle
        texture_s += perf_counter() - end
    step_ms, posterior_ms, texture_ms = np.array([step_s, posterior_s, texture_s]) * 1000 / 200
    with capsys.disabled():
        print(f"\nCloud timing (10x256 ghosts, 10 candidates, 200 calls): step {step_ms:.3f} ms, posterior {posterior_ms:.3f} ms, combined {step_ms + posterior_ms:.3f} ms; texture {texture_ms:.3f} ms")
    assert step_ms + posterior_ms < 2
    assert posterior_ms < 1
    assert texture_ms < 1


def test_equal_width_maximizes_size_penalty():
    c = PossibilityCloud(30, 640, 480)
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    scores = c.likelihood([[320, 240, w, 10] for w in (20, 22, 18)])[:, 0]
    assert scores[0] > scores[1] and scores[0] > scores[2]
    sigma = c.cfg.obs_sigma_k * 20 + c.cfg.obs_sigma_floor_px
    g = c.get_ghosts()[1]
    spatial = (np.exp(-0.5 * np.square(g['xy'] - [320, 240]).sum(axis=1) / sigma**2) * g['w']).sum() / (2 * np.pi * sigma**2)
    assert scores[0] == pytest.approx(spatial)


def test_blind_needs_no_affine_or_detections(monkeypatch):
    from unittest.mock import Mock
    import primesol.cloud as module
    c = PossibilityCloud(30, 640, 480)
    c.start(1, 320, 240, 60, 0, 20, 10, 0)
    before = c.get_ghosts()[1]['xy']
    affine = Mock(side_effect=AssertionError('blind frame uses affine'))
    monkeypatch.setattr(module, '_affine', affine)
    c.step(0.1, None, True, [object()])
    affine.assert_not_called()
    assert c.mass(1) == 1
    assert not np.array_equal(before, c.get_ghosts()[1]['xy'])


@pytest.mark.parametrize('fps', [9.4, 30])
@pytest.mark.parametrize('cx,pd', [(10000, None), (320, np.zeros((2, 2)))])
def test_no_negative_information_preserves_nonuniform_weights(fps, cx, pd):
    c = PossibilityCloud(fps, 640, 480, stationary(ess_ratio=0))
    c.start(1, cx, 240, 0, 0, 20, 10, 0)
    state = c._clouds[1]
    weights = np.arange(1, c.cfg.n_ghosts + 1, dtype=float)
    state.weights = weights / weights.sum()
    before = state.weights.copy()
    advance(c, 5, fps=fps, pd_map=pd)
    np.testing.assert_array_equal(state.weights, before)
    assert c.mass(1) == 1


def test_weight_floor_clamps_instead_of_mixing():
    cfg = stationary(ess_ratio=0, weight_floor=0.1)
    c = PossibilityCloud(30, 640, 480, cfg)
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    state = c._clouds[1]
    weights = np.arange(1, cfg.n_ghosts + 1, dtype=float)
    state.weights = weights / weights.sum()
    expected = np.maximum(state.weights, cfg.weight_floor / cfg.n_ghosts)
    expected /= expected.sum()
    c.step(0.1, T, False, [], np.zeros((2, 2)))
    np.testing.assert_allclose(state.weights, expected, rtol=1e-14, atol=0)


def test_entering_turn_refreshes_angular_velocity():
    cfg = replace(CloudConfig(), mode_switch_rate=1e6, mode_prior=(0, 1, 0, 0))
    c = PossibilityCloud(30, 640, 480, cfg)
    c.start(1, 320, 240, 60, 0, 20, 10, 0)
    state = c._clouds[1]
    state.mode.fill(0)
    state.omega.fill(100)
    c.step(0.01, T, True, [])
    assert np.all(state.mode == 1)
    assert abs(state.omega.mean()) < 0.2 * cfg.turn_rate_sigma
    assert state.omega.std() == pytest.approx(cfg.turn_rate_sigma, rel=0.2)


def test_resampling_jitters_velocity_and_turn_rate():
    c = PossibilityCloud(30, 640, 480)
    c.start(1, 320, 240, 0, 0, 20, 10, 0)
    state = c._clouds[1]
    state.velocity.fill(0)
    state.omega.fill(0)
    c._resample(state)
    assert state.velocity.std() == pytest.approx(0.5 * c.cfg.velocity_sigma * state.width, rel=0.2)
    assert state.omega.std() == pytest.approx(0.1 * c.cfg.turn_rate_sigma, rel=0.2)
    assert np.all(np.linalg.norm(state.velocity, axis=1) <= c.cfg.max_speed * state.width)


def test_cache_main_uses_video_stem_and_real_mp4(tmp_path):
    import cv2
    folder = tmp_path / 'videos'
    folder.mkdir()
    video = folder / 'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    if not writer.isOpened():
        writer.release()
        pytest.skip('MP4 codec unavailable')
    try:
        for i in range(3):
            writer.write(np.full((48, 64, 3), i * 30, np.uint8))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(video))
    ok, _ = capture.read()
    capture.release()
    if not ok:
        pytest.skip('MP4 decoding unavailable')
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/cache_pd_maps.py'))
    out = tmp_path / 'cache'
    assert module['main']([str(folder), '--out', str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ['clip_pd.npz']
    with np.load(out / 'clip_pd.npz') as saved:
        assert saved['maps'].shape == (3, 18, 32)
        assert saved['maps'].dtype == np.uint8
        assert saved['fps'] == pytest.approx(10)
