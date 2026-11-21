"""synth/recipe.py: one row, one meaning for stills, 2d clips and 3d clips."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from synth import recipe, stills

SHEET = Path(__file__).resolve().parents[1] / "synth" / "presets" / "stills_baseline.csv"


def rows():
    return {r.name: r for r in recipe.read_sheet(SHEET)}


def test_video_columns_default_when_missing():
    r = rows()["base_forest"]
    assert (r.clips, r.seconds, r.fps, r.pipeline) == (4, 12.0, 30, "2d")


def test_video_columns_parse_and_validate(tmp_path):
    sheet = tmp_path / "s.csv"
    sheet.write_text("name,environment,drones,size_px,path,hazards,pictures,seed,clips,seconds,fps,pipeline\n"
                     "a,city,2,30-60,free,none,3,9,2,6,24,both\n", encoding="utf-8")
    r = recipe.read_sheet(sheet)[0]
    assert (r.clips, r.seconds, r.fps, r.pipeline) == (2, 6.0, 24, "both")
    bad = tmp_path / "b.csv"
    bad.write_text(sheet.read_text().replace(",both", ",5d"), encoding="utf-8")
    with pytest.raises(ValueError, match="pipeline"):
        recipe.read_sheet(bad)


def test_same_row_same_knobs_through_both_adapters():
    r = rows()["dusk_far"]
    again = recipe.read_sheet(SHEET, ["dusk_far"])[0]
    assert recipe.row_to_knobs(r) == recipe.row_to_knobs(again)
    assert recipe.generate_args(r) == recipe.generate_args(again)
    assert recipe.synth3d_set(r) == recipe.synth3d_set(again)
    k = recipe.row_to_knobs(r)
    g, d3 = recipe.generate_args(r), recipe.synth3d_set(r)
    assert g["set"]["n_drones"] == [2, 2] and "drone.n_drones=[2, 2]" in d3["set"]      # same drone count
    assert g["set"]["seconds"] == [12.0, 12.0] and "clip.seconds=12.0" in d3["set"]     # same clip length
    assert g["set"]["photo_category"] == ["sunset"] and "sky.hdri=[belfast_sunset]" in d3["set"]
    assert k["dusk"] and g["set"]["brightness"] == [0.62, 0.62]


def test_stills_preset_uses_the_2d_mapping():
    r = rows()["base_forest"]
    p = stills._preset_for(r)
    g = recipe.generate_args(r)
    for key in ("n_drones", "size_px", "pass_behind_prob", "photo_category", "exit_rate_per_min"):
        assert p[key] == g["set"][key]


def test_2d_overrides_are_accepted_by_generate():
    from synth.generate import parse_overrides
    for r in rows().values():
        g = recipe.generate_args(r)
        items = [f"{k}={recipe._flow(v)}" for k, v in g["set"].items()]
        assert parse_overrides(items)["n_drones"] == [r.drones, r.drones]


def test_3d_overrides_are_accepted_by_synth3d():
    preset = pytest.importorskip("synth3d.preset")
    for r in rows().values():
        loaded = preset.load_preset(overrides=recipe.synth3d_set(r)["set"])
        assert loaded["drone"]["n_drones"] == [r.drones, r.drones]


def test_dry_run_writes_recipe_json_with_row_and_seed(tmp_path, capsys):
    rc = recipe.main(["--sheet", str(SHEET), "--rows", "base_forest", "--videos", "--pipeline", "both", "--dry-run",
                      "--assets", "ASSETS", "--out", str(tmp_path / "out")])
    assert rc == 0
    rec = json.loads((tmp_path / "out" / "recipe.json").read_text())
    row = rec["rows"][0]
    assert row["name"] == "base_forest" and row["seed"] == 1
    runs = {x["pipeline"]: x for x in row["runs"]}
    assert set(runs) == {"2d", "3d"}
    cmd = runs["2d"]["cmd"]
    assert cmd[cmd.index("--seed") + 1] == "1" and Path(cmd[cmd.index("--preset") + 1]).stem == "base_forest"
    assert not (tmp_path / "out" / "base_forest" / "2d" / "clips").exists()           # nothing was rendered
    assert "synth.generate" in capsys.readouterr().out


def test_no_local_paths_in_recipe_module():
    assert "C:/Users" not in Path(recipe.__file__).read_text() and "C:\\Users" not in Path(recipe.__file__).read_text()
