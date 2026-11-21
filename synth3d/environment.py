"""Apply a shot's lighting, with a small fallback for the stand-in village."""

from contextlib import contextmanager
from importlib import import_module
from math import cos, radians, sin
import os
from pathlib import Path

import bpy
from mathutils import Vector

from synth3d.shotpath import number


# HDRI name, strength, sun elevation, sun strength, sun RGB, sun diameter.
PRESETS = {
    "noon": ("noon_grass", .65, 55, 4, (1, .96, .9), .6),
    "overcast": ("farmland_overcast", .85, 45, .3, (.92, .96, 1), 40),
    "dusk": ("belfast_sunset", .75, 8, 1.2, (1, .58, .3), 1.2),
}


def _world_environment():
    try:
        return import_module("synth3d.world.environment")
    except ModuleNotFoundError as exc:
        if exc.name not in {"synth3d.world", "synth3d.world.environment"}:
            raise
        return None


@contextmanager
def apply_environment(scene, params, assets):
    """Yield the effective settings for a clip with an explicit env block."""
    if not params:
        yield None
        return
    options = dict(params)
    options.pop("exposure", None)  # Applied to RGB in the renderer.
    if "time_of_day" in options:
        options.setdefault("preset", options.pop("time_of_day"))
    if not options:
        yield None
        return
    if "sun_elev" in options:
        options.setdefault("sun_elevation_deg", options.pop("sun_elev"))
    if "sun_elevation_deg" in options:
        options.setdefault("sun_from_hdri", False)
    if "haze" in options:
        options.setdefault("fog", options.pop("haze"))
    if "fog" in options:
        fog = number(options.pop("fog"), "env.fog", 0)
        if fog > 1:
            raise ValueError("env.fog must be within [0, 1]")
        options.setdefault("fog_density", .05 * fog)
    module = _world_environment()
    if module is not None:
        # The world asset locator reads this environment variable lazily.
        if assets is not None:
            os.environ["PRIMESOL_ASSETS"] = str(assets)
        applied = module.apply_environment(scene, **options)
        yield {"backend": "world", "settings": applied}
        return
    with _lighting(scene, options, assets) as applied:
        yield applied


@contextmanager
def _lighting(scene, options, assets):
    preset = options.get("preset", "noon")
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError(f"Unknown fallback environment preset {preset!r}")
    hdri, strength, elev, energy, color, angle = PRESETS[preset]
    settings = {"hdri_name": hdri, "hdri_strength": strength, "hdri_rotation_deg": 0,
                "sun_elevation_deg": elev, "sun_azimuth_deg": 225, "sun_strength": energy,
                "sun_color": color, "sun_angle_deg": angle}
    settings.update({key: options[key] for key in settings.keys() & options.keys()})
    for key in settings.keys() - {"hdri_name", "sun_color"}:
        settings[key] = number(settings[key], f"env.{key}", 0 if key.endswith("strength") else None)
    hdri = settings["hdri_name"]
    color = settings["sun_color"]
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ValueError("env.sun_color needs three RGB components")
    settings["sun_color"] = tuple(number(value, "env.sun_color channel", 0) for value in color)
    if not -90 <= settings["sun_elevation_deg"] <= 90 or not 0 <= settings["sun_angle_deg"] <= 180:
        raise ValueError("env.sun_elevation_deg must be in [-90, 90] and sun_angle_deg in [0, 180]")
    elevation, azimuth = (radians(settings[key]) for key in ("sun_elevation_deg", "sun_azimuth_deg"))
    sunward = Vector((cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth), sin(elevation)))
    filename = f"{hdri}_2k.exr"
    path = assets / f"ph_hdri_{hdri}" / filename if assets else None
    image = next((img for img in bpy.data.images if img.packed_file and Path(img.filepath).name == filename), None)
    if options.get("sky") == "procedural":
        image = None
    elif image is None and path and path.is_file():
        image = bpy.data.images.load(str(path), check_existing=True)

    original_world = scene.world
    suns = [(obj, obj.hide_render) for obj in scene.objects if obj.type == 'LIGHT' and obj.data.type == 'SUN']
    world = bpy.data.worlds.new("Shot sky")
    light = bpy.data.lights.new("Shot sun", 'SUN')
    sun = bpy.data.objects.new(light.name, light)
    try:
        world.use_nodes = True
        world.sun_threshold = 0
        nodes, links = world.node_tree.nodes, world.node_tree.links
        background = nodes.get("Background")
        background.inputs["Strength"].default_value = settings["hdri_strength"]
        if image is not None:
            sky = nodes.new("ShaderNodeTexEnvironment")
            sky.image = image
            coord = nodes.new("ShaderNodeTexCoord")
            outward = nodes.new("ShaderNodeVectorMath")
            outward.operation = 'SCALE'
            outward.inputs["Scale"].default_value = -1
            rotation = nodes.new("ShaderNodeVectorRotate")
            rotation.rotation_type = 'Z_AXIS'
            rotation.inputs["Angle"].default_value = radians(-settings["hdri_rotation_deg"])
            links.new(coord.outputs["Normal"], outward.inputs[0])
            links.new(outward.outputs["Vector"], rotation.inputs["Vector"])
            links.new(rotation.outputs["Vector"], sky.inputs["Vector"])
        else:
            sky = nodes.new("ShaderNodeTexSky")
            sky.sky_type = 'HOSEK_WILKIE'
            sky.sun_direction = sunward
        links.new(sky.outputs["Color"], background.inputs["Color"])
        scene.world = world
        light.energy = settings["sun_strength"]
        light.color = settings["sun_color"]
        light.angle = radians(settings["sun_angle_deg"])
        sun.rotation_euler = (-sunward).to_track_quat('-Z', 'Y').to_euler()
        scene.collection.objects.link(sun)
        for obj, _ in suns:
            obj.hide_render = True
        ignored = sorted(options.keys() - settings.keys() - {"preset", "sky"})
        yield {"backend": "stand_in", "preset": preset, "settings": settings,
               "sky": "hdri" if image is not None else "procedural", "ignored": ignored}
    finally:
        scene.world = original_world
        for obj, hidden in suns:
            obj.hide_render = hidden
        bpy.data.objects.remove(sun, do_unlink=True)
        bpy.data.lights.remove(light)
        bpy.data.worlds.remove(world)
