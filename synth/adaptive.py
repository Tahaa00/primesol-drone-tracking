"""Turn the worst object bins (eval/object_bins.py summary) into a new generator preset.

    python -m synth.adaptive --bins object_bins_summary.json --preset stress --round 1 [--focus 0.3] [--out-dir DIR]

Mix rule: 70 % original preset, 30 % failure-focused. A range knob cannot hold a mixture, so its edges move
`focus` of the way to the failing window (never outside the original range); choice maps and probabilities blend
70/30. Then `python -m synth.generate --preset synth/presets/adaptive_<round>.yaml ...` (a path is accepted).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

PRESET_DIR = Path(__file__).parent / "presets"
INT_KNOBS = {"birds"}
# bins dimension -> preset knob
DIM_TO_KNOB = {"width": "size_px", "k_speed_mps": "speed_mps", "near_crossing": "crossing_prob",
               "k_weather": "weather", "k_brightness": "brightness", "k_occlusion": "occlusion",
               "visible_frac": "occlusion", "k_birds": "birds"}
RANGE_KNOBS = {"size_px", "speed_mps", "brightness", "birds"}
PROB_KNOBS = {"crossing_prob", "occlusion"}
MIN_N = 5


def _badness(b):
    return (1.0 - (b["recall"] if b["recall"] is not None else 1.0)) + b["id_switches"] / max(b["n"], 1)


def worst_bins(summary, min_n=MIN_N):
    """{dim: (label, bin)}: the worst bin of each mapped dimension, only when worse than the overall."""
    base = _badness(summary["overall"]) if summary["overall"]["n"] else 0.0
    out = {}
    for dim, bins in summary.get("dims", {}).items():
        if dim not in DIM_TO_KNOB:
            continue
        cand = [(lab, b) for lab, b in bins.items() if b["n"] >= min_n]
        if cand:
            lab, b = max(cand, key=lambda x: _badness(x[1]))
            if _badness(b) > base:
                out[dim] = (lab, b)
    return out


def _blend_range(cur, lo, hi, focus, knob):
    lo0, hi0 = (cur, cur) if isinstance(cur, (int, float)) else (float(cur[0]), float(cur[1]))
    flo, fhi = max(lo, lo0), min(hi, hi0)
    if flo > fhi:                       # failing window outside the preset range: keep the preset
        return cur
    nlo, nhi = (1 - focus) * lo0 + focus * flo, (1 - focus) * hi0 + focus * fhi
    if knob in INT_KNOBS:
        return [int(round(nlo)), max(int(round(nlo)), int(round(nhi)))]
    return [round(nlo, 4), round(max(nlo, nhi), 4)]


def weights_from_failures(bins_summary: dict, preset_dict: dict, focus: float = 0.3, min_n: int = MIN_N) -> dict:
    """New preset dict in the same value formats as the input ([lo, hi], {choice: prob}, scalar)."""
    p = copy.deepcopy(preset_dict)
    for dim, (_, b) in worst_bins(bins_summary, min_n).items():
        knob = DIM_TO_KNOB[dim]
        if knob in RANGE_KNOBS and knob in p:
            if "lo" in b:
                p[knob] = _blend_range(p[knob], b["lo"], b["hi"], focus, knob)
            elif isinstance(b.get("value"), (int, float)) and not isinstance(b["value"], bool):
                p[knob] = _blend_range(p[knob], b["value"], b["value"], focus, knob)
        elif knob in PROB_KNOBS:
            weak_vis = dim != "visible_frac" or b.get("hi", 9) <= 0.9
            if weak_vis and b.get("value", True) is not False:
                p[knob] = round((1 - focus) * float(p.get(knob, 0.0)) + focus, 4)
        elif knob == "weather" and "value" in b:
            cur = p.get("weather", {"none": 1.0})
            cur = {cur: 1.0} if isinstance(cur, str) else dict(cur)
            tot = sum(cur.values()) or 1.0
            new = {k: (1 - focus) * v / tot for k, v in cur.items()}
            new[str(b["value"])] = new.get(str(b["value"]), 0.0) + focus
            p["weather"] = {k: round(v, 4) for k, v in new.items()}
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", required=True, help="object_bins_summary.json")
    ap.add_argument("--preset", required=True, help="preset name or YAML path")
    ap.add_argument("--round", required=True)
    ap.add_argument("--focus", type=float, default=0.3)
    ap.add_argument("--out-dir", default=str(PRESET_DIR))
    a = ap.parse_args(argv)
    src = Path(a.preset)
    if not src.exists():
        src = PRESET_DIR / f"{a.preset}.yaml"
    new = weights_from_failures(json.loads(Path(a.bins).read_text(encoding="utf-8")),
                                yaml.safe_load(src.read_text(encoding="utf-8")), a.focus)
    out = Path(a.out_dir) / f"adaptive_{a.round}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# adaptive preset round {a.round}: {a.focus:.0%} failure-focused, rest from {src.name}\n"
                   + yaml.safe_dump(new, sort_keys=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
