import json
import sys
from pathlib import Path

import pytest
import yaml

optuna = pytest.importorskip("optuna")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml import genopt  # noqa: E402


def test_space_file_is_valid_and_uses_known_generator_knobs():
    from synth import generate
    space = genopt.load_space()
    known = generate.RANGE_KNOBS | generate.OTHER_KNOBS | generate.CHOICE_KNOBS
    assert space["knobs"]
    for k in space["knobs"]:
        assert k in known, k


def test_suggest_produces_valid_generator_overrides():
    from synth import generate
    study = optuna.create_study()
    seen = {}

    def obj(trial):
        seen.update(genopt.suggest(trial, genopt.load_space()))
        return 0.0
    study.optimize(obj, n_trials=1)
    assert abs(seen["tone"]["dark"] + seen["tone"]["light"] - 1) < 1e-3
    assert seen["size_px"][0] <= seen["size_px"][1]
    parsed = generate.parse_overrides(genopt.set_args(seen)[1::2])  # raises on bad knob/value
    assert set(parsed) == set(seen)


def _fake_generator(calls):
    def gen(params, out_dir, seed, n_clips):
        calls.append((params, seed, n_clips))
        d = Path(out_dir) / "clips" / "c0"
        d.mkdir(parents=True)
        (d / "clip.mp4").write_bytes(b"")
        (d / "gt.txt").write_text("1,1,0,0,5,5,1,-1,-1\n")
        return Path(out_dir)
    return gen


def _fake_proxy(real, synth, n_crops, seed):
    assert len(synth) == 1
    return {"auroc": 0.5, "kid": None, "size_ks": 0.1}


def test_study_runs_resumes_and_writes_outputs(tmp_path):
    space = genopt.load_space()
    calls, fc = [], []
    m = genopt.run_study(space, _fake_generator(calls), _fake_proxy, ["r"], tmp_path, trials=4, n_clips=2,
                         full_check=lambda root, wd: fc.append(wd) or {"f1": 0.8}, full_check_every=2)
    assert len(calls) == 4 and calls[0][2] == 2
    assert len(fc) == 2  # trials 2 and 4
    assert m["proxy"]["auroc"] == 0.5 and abs(m["value"] - 0.55) < 1e-9
    assert yaml.safe_load((tmp_path / "best_params.yaml").read_text())["size_px"]
    assert json.loads((tmp_path / "metrics.json").read_text())["n_trials"] == 4
    # resume: same total -> no new trials; higher total -> only the difference
    genopt.run_study(space, _fake_generator(calls), _fake_proxy, ["r"], tmp_path, trials=4)
    assert len(calls) == 4
    genopt.run_study(space, _fake_generator(calls), _fake_proxy, ["r"], tmp_path, trials=5)
    assert len(calls) == 5


def test_full_check_off_by_default(tmp_path):
    calls = []
    genopt.run_study(genopt.load_space(), _fake_generator(calls), _fake_proxy, ["r"], tmp_path, trials=2,
                     full_check=lambda *a: pytest.fail("must not run"), full_check_every=0)
    assert len(calls) == 2


def test_set_args_formats_lists_and_dicts():
    a = genopt.set_args({"jpeg_quality": 80, "size_px": [10.0, 200.0], "tone": {"dark": 0.5, "light": 0.5}})
    assert a[1] == "jpeg_quality=80"
    assert json.loads(a[3].split("=", 1)[1]) == [10.0, 200.0]
    assert yaml.safe_load(a[5].split("=", 1)[1]) == {"dark": 0.5, "light": 0.5}


def test_guard_holdout_refuses_holdout_clips(tmp_path):
    root = tmp_path / "bench"
    for n in ("s/a", "s/b"):
        (root / n).mkdir(parents=True)
    (root / "split.json").write_text(json.dumps({"tune": ["s/a"], "holdout": ["s/b"]}))
    genopt.guard_holdout([root / "s" / "a"])  # tune clip is fine
    with pytest.raises(SystemExit, match="holdout"):
        genopt.guard_holdout([root / "s" / "b"])
    with pytest.raises(SystemExit, match="holdout"):
        genopt.guard_holdout([root / "s" / "a", root / "s" / "b"], bench_root=root)


def test_nan_proxy_prunes_trial_and_study_continues(tmp_path):
    space = genopt.load_space()
    nan = float("nan")
    obj = genopt.make_objective(space, lambda p, d, s, n: d, lambda *a: {"auroc": nan, "size_ks": nan},
                                [], tmp_path, 1, 1)
    study = optuna.create_study()
    study.optimize(obj, n_trials=2)  # must not raise
    assert all(t.state.name == "PRUNED" for t in study.trials)
    with pytest.raises(SystemExit):
        genopt.write_results(study, tmp_path)
