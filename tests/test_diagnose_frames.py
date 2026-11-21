from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_frames import diagnose


def test_temporal_fragments_false_positives_and_global_assignment(tmp_path):
    gt, pred = tmp_path/'gt.txt', tmp_path/'pred.txt'
    gt.write_text(''.join(f'{f},1,10,10,20,20,1,1,1\n' for f in range(1,7)))
    pred.write_text('1,1,10,10,20,20\n2,1,10,10,20,20\n4,2,10,10,20,20\n5,2,10,10,20,20\n6,9,100,100,20,20\n')
    result = diagnose(gt, pred, tmp_path/'out')
    assert result['metrics']['num_misses'] == 2
    assert result['metrics']['num_false_positives'] == 1
    assert result['metrics']['num_switches'] == 1
    assert result['gt_ids'][1]['fragments'] == 1
    assert result['gt_ids'][1]['predicted_coverage'] == {1:2, 2:2}
    assert result['global_id_assignment'][1] in (1,2)
    frames = pd.read_csv(tmp_path/'out/frames.csv')
    assert frames.fn.sum() == 2 and frames.fp.sum() == 1
    coverage = pd.read_csv(tmp_path/'out/coverage.csv')
    assert coverage.frames.sum() == 6


def test_empty_predictions(tmp_path):
    gt, pred = tmp_path/'gt.txt', tmp_path/'pred.txt'
    gt.write_text('1,1,10,10,20,20,1,1,1\n')
    pred.write_text('')
    result = diagnose(gt, pred, tmp_path/'out')
    assert result['gt_ids'][1]['fn'] == 1
    assert result['global_id_assignment'] == {}
