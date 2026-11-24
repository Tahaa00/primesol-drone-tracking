import importlib.util
import json
from pathlib import Path

from eval import real_bench as rb

_spec = importlib.util.spec_from_file_location("fetch_real_bench", Path(__file__).parents[1] / "scripts" / "fetch_real_bench.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


def make_clips(root, n, sets=("halmstad", "dut")):
    for i in range(n):
        d = Path(root) / sets[i % len(sets)] / f"seq{i:02d}"
        (d / "gt").mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"x")
        (d / "gt" / "gt.txt").write_text("1,1,0,0,5,5,1,1,1\n")


def test_split_is_deterministic_disjoint_and_persisted(tmp_path):
    make_clips(tmp_path, 10)
    tune = rb.list_clips(tmp_path, "tune")
    hold = rb.list_clips(tmp_path, "holdout")
    assert len(tune) == 7 and len(hold) == 3
    assert not set(tune) & set(hold)
    assert sorted(tune + hold) == rb.list_clips(tmp_path, "all")
    sp = json.loads((tmp_path / "split.json").read_text())
    assert sp["holdout"] == sorted(h.relative_to(tmp_path).as_posix() for h in hold)
    assert rb.list_clips(tmp_path, "holdout") == hold  # stable on re-read


def test_same_seed_same_split_other_seed_differs(tmp_path):
    names = [f"halmstad/s{i}" for i in range(20)]
    a = rb.make_split(names, seed=1)
    assert a == rb.make_split(names, seed=1)
    assert a["holdout"] != rb.make_split(names, seed=2)["holdout"]


def test_new_clips_never_move_existing(tmp_path):
    make_clips(tmp_path, 6)
    before = rb.load_or_create_split(tmp_path)
    for i in range(6, 12):
        d = tmp_path / "dut" / f"seq{i:02d}"
        (d / "gt").mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"x")
        (d / "gt" / "gt.txt").write_text("1,1,0,0,5,5,1,1,1\n")
    after = rb.load_or_create_split(tmp_path)
    assert set(before["holdout"]) <= set(after["holdout"])
    assert set(before["tune"]) <= set(after["tune"])
    assert len(after["tune"]) + len(after["holdout"]) == 12


def test_incomplete_dirs_ignored_and_empty_root(tmp_path):
    (tmp_path / "halmstad" / "bad").mkdir(parents=True)
    assert rb.list_clips(tmp_path, "tune") == []
    assert rb.list_clips(tmp_path / "missing", "all") == []


def test_two_clips_one_each_side():
    sp = rb.make_split(["a/1", "a/2"])
    assert len(sp["tune"]) == 1 and len(sp["holdout"]) == 1


def test_parse_box_lines_and_mot_lines():
    boxes = fetch.parse_box_lines("1,2,3,4\n\nnan,nan,nan,nan\n5 6 0 0\n10\t20\t30\t40\n")
    assert boxes == [(1, 2, 3, 4), None, None, None, (10, 20, 30, 40)]
    assert fetch.mot_lines(boxes) == ["1,1,1.00,2.00,3.00,4.00,1,1,1", "5,1,10.00,20.00,30.00,40.00,1,1,1"]
    # a blank line keeps its frame slot; truncation to the frame count still works
    assert fetch.parse_box_lines("1,2,3,4\n\n5,6,7,8\n")[:2] == [(1, 2, 3, 4), None]


def test_halmstad_pairs_filters_drone_and_modality():
    tree = [("Data/Video_V/V_DRONE_001.mp4", 10), ("Data/Video_V/V_DRONE_001_LABELS.mat", 2),
            ("Data/Video_V/V_BIRD_001.mp4", 5), ("Data/Video_V/V_BIRD_001_LABELS.mat", 1),
            ("Data/Video_IR/IR_DRONE_001.mp4", 7), ("Data/Video_IR/IR_DRONE_001_LABELS.mat", 1),
            ("Data/Video_V/V_DRONE_002.mp4", 9)]  # no labels -> dropped
    v = fetch.halmstad_pairs(tree, "V")
    assert list(v) == ["V_DRONE_001"] and v["V_DRONE_001"]["video"][1] == 10
    assert list(fetch.halmstad_pairs(tree, "IR")) == ["IR_DRONE_001"]


def test_dut_convert_dry_run_lists_sequences(tmp_path, capsys):
    (tmp_path / "img" / "seqA").mkdir(parents=True)
    (tmp_path / "img" / "seqA" / "0001.jpg").write_bytes(b"x")
    fetch.convert_dut(tmp_path, tmp_path / "out", yes=False, limit=0)
    assert "1 sequences" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
