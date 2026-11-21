"""Verify GT isolation, exact ablations, metadata and degradation calibration."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from oracle_detections import generate
from eval_idlayer import load_cache


@pytest.fixture
def inputs(tmp_path):
    n = 600
    meta = dict(frames=np.arange(1, n + 1), boxes=np.empty((0, 4)), scores=np.empty(0),
                frame_index=np.empty(0, dtype=int), T=np.tile(np.eye(3)[:2], (n, 1, 1)),
                blind=np.zeros(n, dtype=bool), stab_ms=np.arange(n, dtype=float),
                width=np.array(640), height=np.array(480), fps=np.array(30.), n_frames=np.array(n))
    template = tmp_path / 'example.npz'
    np.savez_compressed(template, **meta)
    # One interior and one border trajectory; identifiers must never enter cache.
    rows = [[f, identity, 100 if identity == 91 else 1, 40, 30, 20, 1, 1, 1]
            for f in range(1, n + 1) for identity in (91, 987)]
    gt = tmp_path / 'gt.txt'
    np.savetxt(gt, rows, delimiter=',')
    return gt, template, tmp_path, meta


def make(inputs, level, seed=0):
    gt, template, folder, _ = inputs
    out = folder / (level + str(seed) + '.npz')
    stats = generate(gt, template, out, level, seed)
    return load_cache(out), stats


def test_l0_exact_boxes_no_identity_and_metadata_preserved(inputs):
    data, stats = make(inputs, 'L0')
    rows = np.loadtxt(inputs[0], delimiter=',')
    assert np.array_equal(data['boxes'], np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
    assert np.array_equal(data['frame_index'], rows[:, 0])
    assert np.all(data['scores'] == .9)
    assert set(data) == set(inputs[3])
    for key in ('T', 'blind', 'stab_ms', 'width', 'height', 'fps', 'n_frames', 'frames'):
        assert np.array_equal(data[key], inputs[3][key])
    assert stats['tp_retention'] == 1


@pytest.mark.parametrize('level,recall', [('L1', .95), ('L2', .90), ('L3', .85)])
def test_noisy_recall_reproducibility_and_score_bounds(inputs, level, recall):
    a, stats = make(inputs, level)
    b, _ = make(inputs, level)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert abs(stats['tp_retention'] - recall) <= 2 / stats['gt_boxes']
    assert stats['single_misses'] == 24
    assert ((a['scores'] >= .1) & (a['scores'] <= .95)).all()
    assert (a['boxes'][:, :2] >= 0).all()
    assert (a['boxes'][:, 2:] <= [640, 480]).all()
    if level != 'L1':
        assert stats['branch_boxes'] == (2 if level == 'L2' else 3)
        assert stats['fp_boxes'] >= stats['branch_boxes'] * 180


def test_ablations_share_exact_l2_miss_and_fp_streams(inputs):
    l2, stats = make(inputs, 'L2', 3)
    misses, mstats = make(inputs, 'L0+misses-only', 3)
    fp, fstats = make(inputs, 'L0+FPs-only', 3)
    assert stats['retained_tp'] == mstats['retained_tp']
    assert stats['fp_boxes'] == fstats['fp_boxes']
    # Stable frame order puts all true boxes before FPs in each frame.
    for frame in range(1, 601):
        a = l2['frame_index'] == frame
        b = misses['frame_index'] == frame
        c = fp['frame_index'] == frame
        n_tp = int(b.sum())
        assert np.array_equal(l2['boxes'][a][n_tp:], fp['boxes'][c][2:])
        assert np.array_equal(l2['scores'][a][n_tp:], fp['scores'][c][2:])
        assert np.all(misses['scores'][b] == .9)
    assert mstats['fp_boxes'] == 0
    assert fstats['tp_retention'] == 1


def test_seed_changes_results(inputs):
    a, _ = make(inputs, 'L2', 1)
    b, _ = make(inputs, 'L2', 2)
    assert not np.array_equal(a['boxes'], b['boxes'])
