"""Adapter contract without importing a tracker or any detector runtime."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.cloud import CloudConfig
from primesol.cloud_term import CloudReentryTerm
from primesol.types import Detection

T = np.eye(2, 3)


def candidate(cx=320, cy=240, w=20, h=10):
    return SimpleNamespace(cx=cx, cy=cy, w=w, h=h)


def term():
    return CloudReentryTerm(30, 640, 480)


def test_adapter_end_to_end_drop_and_cost_gate():
    a = term()
    a.on_lost(3, 630, 240, 40, 0, 20, 10, 0)
    a.on_frame(0.25, T, False, [], 640, 480)
    ctx = SimpleNamespace(t_s=0.25, pd_map=None)
    cand = candidate(cx=630)
    cost = a.cost(SimpleNamespace(id=3), cand, ctx)
    assert -a.max_adjustment <= cost < a.new_cost(cand)
    assert a.cost(SimpleNamespace(id=3), candidate(cx=-10000), ctx) == a.max_adjustment
    assert a.ghosts()[3]["xy"].shape == (256, 2)
    assert a.ghosts()[3]["mass"] < 1
    a.on_drop(3, "reacquired")
    assert a.ghosts() == {}
    assert a.cost(SimpleNamespace(track_id=3), cand, ctx) == 0
    assert a.new_cost(cand) == 0
    a.on_drop(3, "expired")


def test_candidates_memoized_once_with_rotated_scaled_camera():
    a = term()
    for i in range(4):
        a.on_lost(i, 100 + i * 100, 240, 0, 0, 20, 10, 0)
    candidates = [candidate(cx=100 + i * 100) for i in range(5)]
    dets = [Detection(np.array([c.cx - 10, 235, c.cx + 10, 245]), 0.9) for c in candidates]
    angle = np.deg2rad(3)
    transform = 1.01 * np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0]])
    with patch.object(a.cloud, "posterior", wraps=a.cloud.posterior) as posterior:
        a.on_frame(1 / 30, transform, False, iter(dets), 640, 480)
        assert posterior.call_count == 0
        ctx = SimpleNamespace(t_s=1 / 30, pd_map=None)
        for _ in range(3):
            for c in candidates:
                for i in range(4):
                    jittered = candidate(c.cx + 0.001 * i, c.cy - 0.001 * i, c.w + 0.001 * i, c.h)
                    cost = a.cost(SimpleNamespace(id=i), jittered, ctx)
                    assert not np.isnan(cost)
                assert np.isfinite(a.new_cost(c))
        assert posterior.call_count == len(candidates)
        a.on_frame(2 / 30, transform, False, dets, 640, 480)
        assert posterior.call_count == len(candidates)
        a.new_cost(candidates[0])
        assert posterior.call_count == len(candidates) + 1


def test_context_candidate_batch_scored_once_if_no_frame_detections():
    a = term()
    for i in range(3):
        a.on_lost(i, 320, 240, 0, 0, 20, 10, 0)
    a.on_frame(0.1, T, True, [], 640, 480)
    candidates = [candidate(cx=300 + i * 10) for i in range(6)]
    ctx = SimpleNamespace(t_s=0.1, pd_map=None, candidates=candidates)
    with patch.object(a.cloud, "posterior", wraps=a.cloud.posterior) as posterior:
        for c in candidates:
            for i in range(3):
                a.cost(SimpleNamespace(id=i), c, ctx)
        assert posterior.call_count == 1
        assert posterior.call_args.args[0].shape == (6, 4)


def test_unknown_candidates_are_cached_across_lost_ids():
    a = term()
    for i in range(3):
        a.on_lost(i, 320, 240, 0, 0, 20, 10, 0)
    a.on_frame(0.1, T, True, [], 640, 480)
    ctx = SimpleNamespace(t_s=0.1)
    with patch.object(a.cloud, "posterior", wraps=a.cloud.posterior) as posterior:
        for i in range(3):
            a.cost(SimpleNamespace(track_id=i), candidate(), ctx)
        a.new_cost((320, 240, 20, 10))
        assert posterior.call_count == 1
        a.on_drop(2, "expired")
        a.cost(SimpleNamespace(id=1), candidate(), ctx)
        assert posterior.call_count == 2
        assert len(a._row(candidate())) == 3


def test_pd_map_setter_persists_and_can_be_cleared():
    a = term()
    a.on_lost(1, 320, 240, 0, 0, 20, 10, 0)
    a.set_pd_map(np.zeros((18, 32), np.float32))
    a.on_frame(0.1, T, False, [], 640, 480)
    assert a.cloud.mass(1) == 1
    a.on_frame(0.2, T, False, [], 640, 480)
    assert a.cloud.mass(1) == 1
    a.set_pd_map(None)
    a.on_frame(0.3, T, False, [], 640, 480)
    assert a.cloud.mass(1) < 1


def test_explicit_frame_map_overrides_setter_and_resize():
    a = term()
    a.on_lost(1, 320, 240, 0, 0, 20, 10, 0)
    a.set_pd_map(np.zeros((2, 2)))
    a.on_frame(0.1, T, False, [], 1280, 720, pd_map=np.full((2, 2), 0.8))
    assert a.cloud.mass(1) < 1
    assert a.cloud.img_w == 1280 and a.cloud.img_h == 720


def test_candidates_are_sky_states_without_detection_prescoring():
    a = term()
    a.on_lost(1, 520, 240, 0, 0, 20, 10, 0)
    transform = np.array([[1, 0, 200], [0, 1, 0]])
    with patch.object(a.cloud, "posterior", wraps=a.cloud.posterior) as posterior:
        a.on_frame(0.1, transform, False, [[310, 235, 330, 245, 0.8]], 640, 480)
        assert posterior.call_count == 0
        ctx = SimpleNamespace(t_s=0.1)
        for cand in ((520, 240, 20, 10), SimpleNamespace(sky_cx=520, sky_cy=240, w=20, h=10),
                     SimpleNamespace(sky_xywh=(520, 240, 20, 10))):
            assert np.isfinite(a.cost(SimpleNamespace(id=1), cand, ctx))
        assert posterior.call_count == 1
        np.testing.assert_allclose(posterior.call_args.args[0], [[520, 240, 20, 10]])
    np.testing.assert_allclose(a.ghosts()[1]["xy"].mean(axis=0), [520, 240], atol=5)


def test_cost_matches_core_posterior_and_empty_cases():
    a = term()
    a.on_frame(0, T, False, [], 640, 480)
    assert a.new_cost(candidate()) == 0
    assert a.ghosts() == {}
    a.on_lost(8, 320, 240, 0, 0, 20, 10, 0)
    ctx = SimpleNamespace(t_s=0, pd_map=None)
    _, p = a.cloud.posterior([[320, 240, 20, 10]])
    expected = np.clip(np.log(p[0, 1]) - np.log(p[0, 0]), -1, 1)
    assert a.cost(SimpleNamespace(id=8), candidate(), ctx) == pytest.approx(expected)
    assert a.new_cost(candidate()) == 0
    with pytest.raises(ValueError):
        a.cost(SimpleNamespace(id=8), candidate(), SimpleNamespace(t_s=1))


def test_config_passes_through_adapter():
    a = CloudReentryTerm(9.4, 1920, 1200, CloudConfig(n_ghosts=32), seed=7)
    a.on_lost(1, 100, 100, 0, 0, 13, 10, 0)
    a.on_frame(0.11, T, True, [], 1920, 1200)
    assert a.ghosts()[1]["xy"].shape == (32, 2)


def test_blind_frame_keeps_last_transform_and_ignores_detections():
    a = term()
    a.on_lost(1, 320, 240, 50, 0, 20, 10, 0)
    a.on_frame(0.1, T, False, [], 640, 480)
    before_T = a._T.copy()
    mass = a.cloud.mass(1)
    with patch('primesol.cloud_term._affine', side_effect=AssertionError('blind affine')):
        a.on_frame(0.2, None, True, [object()], 640, 480)
    np.testing.assert_array_equal(a._T, before_T)
    assert a.cloud.mass(1) == mass


def test_context_timestamp_tolerance():
    a = term()
    a.on_lost(1, 320, 240, 0, 0, 20, 10, 0)
    a.on_frame(0.1, T, False, [], 640, 480)
    for offset in (-0.9e-6, 0, 0.9e-6):
        assert np.isfinite(a.cost(1, candidate(), SimpleNamespace(t_s=0.1 + offset)))
    with pytest.raises(ValueError):
        a.cost(1, candidate(), SimpleNamespace(t_s=0.1 + 1.1e-6))


def test_lost_invalidates_candidate_cache():
    a = term()
    a.on_frame(0, T, False, [], 640, 480)
    assert a.new_cost(candidate()) == 0
    a.on_lost(1, 320, 240, 0, 0, 20, 10, 0)
    assert a.cost(1, candidate(), SimpleNamespace(t_s=0)) < 0


def test_rounding_is_only_for_keys_and_preserves_small_positive_sizes():
    a = term()
    a.on_frame(0, T, False, [], 640, 480)
    cand = candidate(cx=320.001, w=0.004, h=0.003)
    with patch.object(a.cloud, 'posterior', wraps=a.cloud.posterior) as posterior:
        assert a.new_cost(cand) == 0
        np.testing.assert_array_equal(posterior.call_args.args[0], [[320.001, 240, 0.004, 0.003]])
        a.new_cost(candidate(cx=320.002, w=0.004, h=0.003))
        assert posterior.call_count == 1


def test_context_batch_deduplicates_rounded_candidates():
    a = term()
    a.on_frame(0, T, False, [], 640, 480)
    candidates = [candidate(cx=320 + offset) for offset in (0, 0.001, 10, 10.001)]
    ctx = SimpleNamespace(t_s=0, candidates=candidates)
    with patch.object(a.cloud, 'posterior', wraps=a.cloud.posterior) as posterior:
        for cand in candidates:
            a.cost(1, cand, ctx)
        assert posterior.call_count == 1
        assert posterior.call_args.args[0].shape == (2, 4)
