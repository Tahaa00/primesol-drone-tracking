from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from synth3d import environment
from synth3d.shot import plan_shot, read_shot
from synth3d.shot_schema import normalize_shot


ROOT = Path(__file__).resolve().parents[1] / "synth3d"


@pytest.mark.parametrize("village", [True, False])
def test_shot_weather_reaches_world_camera_and_resolves(monkeypatch, village):
    presets = yaml.safe_load((ROOT / "world" / "env_presets.yaml").read_text(encoding="utf-8"))
    defaults = presets.pop("defaults")
    root = SimpleNamespace(name="tree_1", type="EMPTY")
    native = SimpleNamespace(name="tree_1_trunk", type="MESH")
    tree = root if village else native
    daylight = SimpleNamespace(name="Daylight", type="LIGHT", hide_render=False)
    objects = {tree.name: tree, **({"Daylight": daylight} if village else {})}
    camera = object()
    scene = SimpleNamespace(camera=camera, objects=ObjectCollection(objects),
                            view_settings=SimpleNamespace(exposure=.5))
    metadata = {"cameras": {"cam_street": {"position": [0, 0, 1.6], "right": [1, 0, 0],
                                           "up": [0, 0, 1], "forward": [0, 1, 0], "hfov_deg": 60}},
                "objects": {}}
    shot = read_shot(ROOT / "shots" / "crossing.yaml", [
        "env.rain=0.5", "env.fog=0.4", "env.wind=0.5", "env.clouds=0.6",
        "env.time_of_day=dusk", "env.sky=procedural", "env.sun_elev=12", "env.exposure=0.25",
    ])
    clip = plan_shot(shot, "crossing", metadata, frames=3)

    def apply(scene_arg, preset, *, camera, **overrides):
        assert scene_arg is scene
        assert camera is scene.camera
        assert tree.name == ("tree_1_crown" if village else "tree_1_trunk")
        assert daylight.hide_render is village
        assert overrides.keys() <= defaults.keys()
        assert preset == "dusk"
        assert overrides == {
            "rain_intensity": .5, "fog_density": pytest.approx(.02), "wind_sway_deg": .5,
            "clouds": .6, "sky": "nishita", "sun_elevation_deg": 12, "sun_from_hdri": False,
            "exposure": .25,
        }
        scene_arg.view_settings.exposure = overrides["exposure"]
        return {**defaults, **presets[preset], **overrides, "time_of_day": preset}

    monkeypatch.setattr(environment, "_world_environment",
                        lambda: SimpleNamespace(apply_environment=apply))
    with environment.apply_environment(scene, clip["env"], None) as applied:
        conditions = json.loads(json.dumps({"env_applied": applied}))
        assert conditions["env_applied"]["settings"]["rain_intensity"] == .5
        assert conditions["env_applied"]["status"] == dict.fromkeys(clip["env"], "done")
        assert scene.view_settings.exposure == .5
    assert root.name == "tree_1"
    assert not daylight.hide_render


class ObjectCollection(dict):
    def __iter__(self):
        return iter(self.values())


def test_fallback_reports_original_shot_fields(monkeypatch):
    def missing_world(name):
        raise ModuleNotFoundError(name)

    @contextmanager
    def lighting(scene, options, assets):
        assert options["rain_intensity"] == .8
        yield {"backend": "stand_in", "settings": {}}

    monkeypatch.setattr(environment, "import_module", missing_world)
    monkeypatch.setattr(environment, "_lighting", lighting)
    params = {"rain": .8, "fog": .4, "wind": .5, "clouds": .6, "time_of_day": "dusk"}
    with environment.apply_environment(None, params, None) as applied:
        assert applied["status"] == {**dict.fromkeys(("rain", "fog", "wind", "clouds"), "stub"),
                                     "time_of_day": "done"}
        assert applied["ignored"] == ["clouds", "fog", "rain", "wind"]


def test_native_keys_take_precedence_over_aliases():
    options = environment._world_options({"preset": "noon", "time_of_day": "dusk", "sky": "hdri",
                                          "hdri_name": "noon_grass", "rain": .8, "rain_intensity": 0,
                                          "fog": .4, "fog_density": .01, "wind": .5,
                                          "tree_sway": 1, "wind_sway_deg": 2})
    assert options == {"preset": "noon", "sky": "hdri", "hdri_name": "noon_grass",
                       "rain_intensity": 0, "fog_density": .01, "wind_sway_deg": 2}


def test_auto_sky_selects_hdri_for_explicit_hdri_settings():
    assert environment._world_options({"sky": "auto", "hdri_name": "noon_grass"}) == {
        "preset": "noon", "sky": "hdri", "hdri_name": "noon_grass",
    }


def test_error_from_world_backend_is_propagated(monkeypatch):
    def apply(*args, **kwargs):
        raise ValueError("invalid world preset")

    monkeypatch.setattr(environment, "_world_environment",
                        lambda: SimpleNamespace(apply_environment=apply))
    scene = SimpleNamespace(camera=None, objects=ObjectCollection(),
                            view_settings=SimpleNamespace(exposure=0))
    with pytest.raises(ValueError, match="invalid world preset"):
        with environment.apply_environment(scene, {"preset": "unknown"}, None):
            pytest.fail("expected the world backend to reject the preset")


@pytest.mark.parametrize(("key", "value"), [("rain", 1.1), ("rain_intensity", -.1),
                                             ("fog_density", .051), ("clouds", 1.1)])
def test_world_weather_ranges_are_validated(key, value):
    with pytest.raises(ValueError, match=rf"env\.{key}"):
        normalize_shot({"env": {key: value}})
