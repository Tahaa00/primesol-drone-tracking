from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_motion_bridge import select_training, configurations


def row(label, a, b, held, train):
    return dict(label=label, scores={'a':{'idf1':a}, 'b':{'idf1':b},
                                    'held':{'idf1':held}, 'OVERALL':{}},
                training={'held':{'idf1':train}})


def test_selection_ignores_held_out_and_ties_prefer_baseline():
    baseline = row('baseline', .8, .7, .1, .75)
    improved = row('bridge', .8, .7, .99, .75)
    assert select_training([baseline, improved], ['a','b'])['label'] == 'baseline'
    improved['training']['held']['idf1'] = .76
    assert select_training([baseline, improved], ['a','b'])['label'] == 'bridge'
    improved['scores']['a']['idf1'] = .79
    assert select_training([baseline, improved], ['a','b'])['label'] == 'baseline'


def test_grid_is_small_and_defaults_first():
    grid = configurations()
    assert len(grid) <= 12 and grid[0] == ('baseline', {})
    assert grid[-1] == ('motion_bridge', {'reentry_motion_bridge':True})
