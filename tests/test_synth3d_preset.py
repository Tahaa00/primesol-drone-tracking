"""Flat preset parsing and repeatable clip sampling without Blender."""

from pathlib import Path

import pytest

from synth3d.preset import PATHS, load_preset, sample_preset
from synth3d.shot import plan_shot
from synth3d.preset_paths import preset_shot

CAMERA = {"position": (0, 0, 1.6), "right": (1, 0, 0), "up": (0, 0, 1),
          "forward": (0, 1, 0), "hfov_deg": 60}
SCENE = {"cameras": {"cam_street": CAMERA}, "objects": {
    "house_2": {"position": (0, 18, 2), "size": (8, 7, 4), "aim": (0, 18, 2)},
    "tree_2": {"position": (-3, 10, 1.5), "size": (2, 2, 3), "aim": (-3, 10, 2.1)},
}}


def test_default_sampling_is_flat_and_repeatable():
    preset = load_preset()
    results = [sample_preset(preset, seed) for seed in range(100)]
    assert sample_preset(preset, 17) == results[17]
    assert len({clip["size_px"] for clip in results}) == len(results)
    assert {clip["n_drones"] for clip in results} == {1, 2, 3}
    assert {clip["path_mode"] for clip in results} == set(PATHS)
    for result in results:
        assert .35 <= result["wingspan_m"] <= .8
        assert 14 <= result["size_px"] <= 36
        assert 3 <= result["speed_mps"] <= 9
        assert result["fps"] == 30
        assert isinstance(result["distractors"], list)


def test_flat_preset_then_ordered_set_overrides(tmp_path):
    path = tmp_path / "alternate.yaml"
    path.write_text(
        'assets_root: "packets # 1" # trailing comment\n'
        'model:\n'
        '  - x500\n'
        '  - hex\n'
        'path_mode: {free: 3, exit_return: 0}\n'
        'width: 640\nfps: 12\n',
        encoding="utf-8",
    )
    settings = load_preset(path, overrides=[
        "width=[320,640]", "fps=8", "seconds=1", "n_drones=1", "model=mavic",
        "model={x500: 0, cf2: 4}", "path_mode={cross: 4, free: 0}", "distractors={bird: 1, insect: 0}",
    ])
    assert settings["assets_root"] == "packets # 1"
    assert load_preset(path)["model"] == ["x500", "hex"]
    for seed in range(15):
        result = sample_preset(settings, seed)
        assert 320 <= result["width"] <= 640 and result["width"] % 2 == 0
        assert result["fps"] == 8 and result["seconds"] == 1
        assert result["n_drones"] == 2 and result["model"] == "cf2"
        assert result["path_mode"] == "cross" and result["distractors"] == ["bird"]


@pytest.mark.parametrize(("override", "error"), [
    ("clip.weidth=360", "Unknown preset key"),
    ("unknown=1", "Unknown preset key"),
    ("samples", "Expected key=value"),
    ("model=[x500, bird]", "model choices"),
    ("path_mode={free: 0, exit_return: 0}", "positive finite sum"),
    ("model={x500: -1, cf2: 2}", "non-negative"),
    ("n_drones=0", "n_drones expects"),
    ("speed_mps=[3, 2]", "range must be ordered"),
    ("speed_mps=[1, 2, 3]", "range must be"),
    ("width=639", "must be even"),
    ("samples=2.5", "samples expects"),
    ("distractors={bird: 1.1}", "probabilities"),
])
def test_invalid_overrides_fail_usefully(override, error):
    with pytest.raises(ValueError, match=error):
        load_preset(overrides=[override])


def test_nested_or_unknown_yaml_keys_are_rejected(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("drone:\n  model: x500\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown preset key 'drone'"):
        load_preset(path)


@pytest.mark.parametrize("mode", PATHS)
def test_sampled_path_mode_produces_a_renderable_shot(mode):
    settings = sample_preset(load_preset(overrides=[
        f"path_mode={mode}", "n_drones=1", "seconds=0.01", "fps=10", "size_px=12",
    ]), 2)
    spec = preset_shot(settings, SCENE)
    shot = plan_shot(spec, "sample", SCENE, (640, 360))
    assert shot["scenario"] == mode and shot["n_frames"] == 1
    assert all(len(drone["positions"]) == 3 for drone in shot["drones"])
    assert len(shot["drones"]) == (2 if mode == "cross" else 1)
