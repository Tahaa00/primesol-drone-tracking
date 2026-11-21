from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.evaluation import load_mot
from scripts.case2.case2_events import find_reentries, match_frames, score_reentries


@pytest.fixture
def labelled_return(tmp_path):
    ground_truth = tmp_path / "gt.txt"
    ground_truth.write_text(
        "1,1,0,0,10,10,1,1,1\n2,1,0,0,10,10,1,1,1\n"
        "3,2,100,100,10,10,1,1,1\n18,1,0,0,10,10,1,1,1\n"
        "18,2,100,100,10,10,1,1,1\n19,1,0,0,10,10,1,1,1\n"
    )
    return load_mot(ground_truth)


def test_minimum_gap_is_counted_from_labels(labelled_return):
    event, = find_reentries(labelled_return)
    assert event.gap_frames == 15
    assert event.first_return == 18
    assert event.other_drone_visible
    assert not find_reentries(labelled_return, min_gap=16)


@pytest.mark.parametrize(("matches", "outcome"), [
    ({2: {1: 7}, 18: {1: 7}}, "same_id"),
    ({2: {1: 7}, 3: {2: 7}, 18: {1: 7}}, "id_used_by_another_drone"),
    ({2: {1: 7}, 18: {1: 8}, 19: {1: 7}}, "different_id"),
    ({18: {1: 7}}, "no_id_before_exit"),
    ({2: {1: 7}}, "return_missed"),
])
def test_all_trackers_score_the_same_return(labelled_return, matches, outcome):
    row, = score_reentries(find_reentries(labelled_return), matches)
    assert row["first_return"] == 18
    assert row["outcome"] == outcome


def test_per_frame_matching_prefers_two_valid_matches_over_one_best_overlap(tmp_path):
    truth = tmp_path / "gt.txt"
    predicted = tmp_path / "pred.txt"
    truth.write_text("18,1,10,0,10,10,1,1,1\n18,2,13,0,10,10,1,1,1\n")
    predicted.write_text("18,7,10,0,10,10\n18,8,7,0,10,10\n")
    assert match_frames(load_mot(truth), load_mot(predicted)) == {18: {1: 8, 2: 7}}
