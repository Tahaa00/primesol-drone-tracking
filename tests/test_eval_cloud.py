"""Synthetic integration checks for weighted cost, PD delivery and decision truth."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('eval_cloud', Path(__file__).parents[1] / 'scripts/eval_cloud.py')
eval_cloud = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_cloud)


def synthetic_cache(path, frames=30):
    # One confirmed ID, a long enough disappearance to become LOST, then return.
    visible = np.r_[np.arange(1, 9), np.arange(20, frames + 1)]
    np.savez(path, frames=np.arange(1, frames + 1), boxes=np.tile([90., 90., 110., 110.], (len(visible), 1)),
             scores=np.full(len(visible), .9), frame_index=visible,
             T=np.tile(np.eye(2, 3), (frames, 1, 1)), blind=np.zeros(frames, bool),
             width=np.array(640), height=np.array(480), n_frames=np.array(frames), fps=np.array(30.),
             stab_ms=np.zeros(frames))


@pytest.mark.parametrize('weight', [0., .5, 1., 2.])
def test_weight_scales_only_cloud_cost(weight):
    term = eval_cloud.WeightedCloudTerm(30, 640, 480, weight)
    term.on_lost(7, 100, 100, 0, 0, 20, 20, 0)
    term.on_frame(.1, np.eye(2, 3), False, [], 640, 480)
    candidate, ctx = (100, 100, 20, 20), SimpleNamespace(t_s=.1)
    base = eval_cloud.CloudReentryTerm.cost(term, 7, candidate, ctx)
    assert term.cost(7, candidate, ctx) == pytest.approx(weight * base)
    if weight == 0:
        assert term.cost(999, candidate, ctx) == 0


def test_replay_sets_normalized_pd_every_frame_and_logs_reentry(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    maps = np.arange(30, dtype=np.uint8)[:, None, None] * np.ones((30, 2, 3), np.uint8)
    pd_dir = tmp_path / 'pd'
    pd_dir.mkdir()
    np.savez(pd_dir / 'synthetic_pd.npz', maps=maps, frames=np.arange(1, 31), fps=30., width=640, height=480)
    delivered = []
    original = eval_cloud.WeightedCloudTerm.set_pd_map

    def record(term, grid):
        delivered.append(grid.copy())
        original(term, grid)

    with patch.object(eval_cloud.WeightedCloudTerm, 'set_pd_map', record):
        row, times, _ = eval_cloud.replay_cache(cache, tmp_path / 'pred.txt', eval_cloud.TrackerConfig(),
                                                weight=.5, pd_dir=pd_dir)
    assert len(delivered) == len(times) == 30
    np.testing.assert_allclose(np.stack(delivered), maps.astype(np.float32) / 255)
    assert all(grid.dtype == np.float32 for grid in delivered)
    assert row['reentries'] == 1
    assert all(len(line.split(',')) == 6 for line in (tmp_path / 'pred.txt').read_text().splitlines())
    import csv
    decisions = list(csv.DictReader((tmp_path / 'pred.decisions.csv').open()))
    recovered = [r for r in decisions if r['decision'] == 'reentry']
    assert len(recovered) == 1
    assert 'new' in dict(json.loads(recovered[0]['cloud_top3_including_new']))
    assert recovered[0]['correct'] == ''  # unknown without GT
    added = json.loads(recovered[0]['cloud_added_costs'])
    # Logging must reflect the bounded relative evidence actually used, rather
    # than the old nonnegative -log(P(old)) diagnostic.
    assert added and all(-.5 <= value <= .5 for value in added.values())
    assert any(value < 0 for value in added.values())


def test_pd_alignment_rejects_shifted_frames(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    np.savez(tmp_path / 'synthetic_pd.npz', maps=np.zeros((30, 2, 3), np.uint8),
             frames=np.arange(30), fps=30., width=640, height=480)
    with pytest.raises(ValueError, match='frames mismatch'):
        eval_cloud.load_pd_maps(tmp_path, 'synthetic', eval_cloud.load_cache(cache))


def test_decision_truth_uses_id_origin_not_numeric_gt_id(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    gt = tmp_path / 'gt.txt'
    gt.write_text(''.join(f'{frame},42,90,90,20,20,1,1,1\n' for frame in range(1, 31)))
    row, _, _ = eval_cloud.replay_cache(cache, tmp_path / 'pred.txt', eval_cloud.TrackerConfig(), gt=gt)
    assert row['reentries_correct'] == row['reentries'] == 1
    assert row['reentries_gt_unknown'] == 0


def test_no_cloud_matches_existing_replay(tmp_path):
    from eval_idlayer import replay_cache
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    eval_cloud.replay_cache(cache, tmp_path / 'ours.txt', eval_cloud.TrackerConfig(), no_cloud=True)
    replay_cache(cache, tmp_path / 'reference.txt', eval_cloud.TrackerConfig())
    assert (tmp_path / 'ours.txt').read_bytes() == (tmp_path / 'reference.txt').read_bytes()


@pytest.mark.parametrize('options, enabled', [
    ([], False),
    (['--cloud'], True),
    (['--cloud-weight', '0'], True),
    (['--pd-maps', 'maps'], True),
    (['--pd-maps', 'maps', '--no-cloud'], False),
])
def test_offline_cloud_entry_points_share_default(monkeypatch, options, enabled):
    import render_cloud_demo

    captured = []
    monkeypatch.setattr(eval_cloud, 'run', captured.append)
    monkeypatch.setattr(render_cloud_demo, 'render', captured.append)
    eval_cloud.main(['--cache-dir', 'cache', '--no-gt', '--out', 'scores', *options])
    render_cloud_demo.main(['--video', 'clip', '--cache', 'cache', '--out', 'demo', *options])
    assert [args.no_cloud for args in captured] == [not enabled, not enabled]


def test_default_replay_does_not_construct_cloud(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    with patch.object(eval_cloud, 'WeightedCloudTerm', side_effect=AssertionError):
        eval_cloud.replay_cache(cache, tmp_path / 'pred.txt', eval_cloud.TrackerConfig())


def test_zero_weight_preserves_baseline_predictions(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    eval_cloud.replay_cache(cache, tmp_path / 'off.txt', eval_cloud.TrackerConfig(), no_cloud=True)
    eval_cloud.replay_cache(cache, tmp_path / 'zero.txt', eval_cloud.TrackerConfig(), weight=0)
    assert (tmp_path / 'off.txt').read_bytes() == (tmp_path / 'zero.txt').read_bytes()


def test_disabled_cloud_ignores_stale_map_directory(tmp_path):
    cache = tmp_path / 'synthetic.npz'
    synthetic_cache(cache)
    out = tmp_path / 'scores'
    missing = tmp_path / 'absent'
    with patch.object(eval_cloud, 'load_pd_maps', side_effect=AssertionError):
        eval_cloud.main(['--no-gt', '--cache-dir', str(tmp_path), '--out', str(out),
                         '--pd-maps', str(missing), '--no-cloud'])
        eval_cloud.replay_cache(cache, tmp_path / 'direct.txt', eval_cloud.TrackerConfig(),
                                pd_dir=missing, no_cloud=True)
    metadata = json.loads((out / 'results.json').read_text())['metadata']
    assert metadata['pd_maps'] is False and metadata['cloud_enabled'] is False
    assert (out / 'synthetic.txt').read_bytes() == (tmp_path / 'direct.txt').read_bytes()
