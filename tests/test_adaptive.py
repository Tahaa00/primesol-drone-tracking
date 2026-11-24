import json

import numpy as np
import yaml

from synth.adaptive import main, weights_from_failures
from synth.generate import load_preset, sample_conditions


def b(n, recall, sw=0, **meta):
    return dict(n=n, recall=recall, fp_near_rate=0.0, id_switches=sw, **meta)


def summary():
    return {"overall": b(100, 0.9), "dims": {
        "width": {"<15": b(30, 0.4, lo=0.0, hi=15.0), "15-30": b(30, 0.95, lo=15.0, hi=30.0),
                  ">60": b(40, 1.0, lo=60.0, hi=float("inf"))},
        "near_crossing": {"True": b(20, 0.5, 3, value=True), "False": b(80, 0.95, value=False)},
        "k_weather": {"fog": b(20, 0.5, value="fog"), "none": b(80, 0.95, value="none")},
        "k_birds": {"low": b(5, 0.99, lo=0, hi=1), "high": b(30, 0.6, lo=3, hi=9)},
        "k_speed_mps": {"low": b(2, 0.0, lo=0, hi=7), "high": b(30, 0.7, lo=12, hi=18)},
    }}


def test_focus_shifts_toward_failures():
    p = load_preset("stress")
    new = weights_from_failures(summary(), p, 0.3)
    assert new["size_px"][0] == 13 and new["size_px"][1] < p["size_px"][1]      # focus on 13..15 px
    assert abs(new["crossing_prob"] - (0.7 * 0.8 + 0.3)) < 1e-6
    assert abs(sum(new["weather"].values()) - 1.0) < 1e-3 and new["weather"]["fog"] > p["weather"]["fog"]
    assert new["birds"][0] > p["birds"][0] and new["birds"][1] <= p["birds"][1]
    assert new["speed_mps"][0] > p["speed_mps"][0]     # the n=2 bin is ignored, the "high" bin is used
    assert p == load_preset("stress")                  # input untouched


def test_valid_for_sample_conditions():
    new = weights_from_failures(summary(), load_preset("stress"))
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = sample_conditions(new, rng)
        assert 13 <= c["size_px"] <= 288 and c["weather"] in new["weather"]
        assert isinstance(c["birds"], int)


def test_no_failures_keeps_preset():
    p = load_preset("fara_like")
    s = {"overall": b(100, 0.9), "dims": {"width": {"<15": b(50, 0.95, lo=0, hi=15)}}}
    assert weights_from_failures(s, p) == p


def test_cli_writes_yaml(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps(summary()))
    main(["--bins", str(tmp_path / "s.json"), "--preset", "stress", "--round", "7", "--out-dir", str(tmp_path)])
    out = yaml.safe_load((tmp_path / "adaptive_7.yaml").read_text())
    sample_conditions(out, np.random.default_rng(1))
