"""Apply shot lighting and weather through the shared world backend."""

from contextlib import contextmanager
from importlib import import_module
from math import cos, radians, sin
from pathlib import Path
import re

from synth3d.shot_schema import _environment
from synth3d.shotpath import number


# HDRI name, strength, sun elevation, sun strength, sun RGB, sun diameter.
PRESETS = {
    "noon": ("noon_grass", .65, 55, 4, (1, .96, .9), .6),
    "overcast": ("farmland_overcast", .85, 45, .3, (.92, .96, 1), 40),
    "dusk": ("belfast_sunset", .75, 8, 1.2, (1, .58, .3), 1.2),
}
_VILLAGE_TREE = re.compile(r"tree_\d+")


def _world_environment():
    try:
        return import_module("synth3d.world.environment")
    except ImportError:
        return None


def _world_options(params):
    options = dict(params)
    options.setdefault("preset", options.pop("time_of_day", "noon"))
    for alias, key in (("sun_elev", "sun_elevation_deg"), ("rain", "rain_intensity"),
                       ("wind", "wind_sway_deg"), ("tree_sway", "wind_sway_deg"),
                       ("fog", "fog_density"), ("haze", "fog_density")):
        if alias in options:
            value = options.pop(alias)
            options.setdefault(key, value * .05 if key == "fog_density" else value)
    if "sun_elevation_deg" in options:
        options.setdefault("sun_from_hdri", False)
    sky = options.pop("sky", "auto")
    if sky == "procedural":
        options["sky"] = "nishita"
    elif sky != "auto":
        options["sky"] = sky
    elif options.keys() & {"hdri_name", "hdri_strength", "hdri_rotation_deg"}:
        options["sky"] = "hdri"
    return options


@contextmanager
def _scene_inputs(scene):
    # The world sway driver recognizes forest trunk/crown names. Let it sway
    # the village tree's whole group around the root at ground level.
    names = []
    daylight = scene.objects.get("Daylight")
    hidden = daylight.hide_render if daylight else None
    for obj in scene.objects:
        if obj.type == 'EMPTY' and _VILLAGE_TREE.fullmatch(obj.name):
            name = obj.name
            wind_name = f"{name}_crown"
            if scene.objects.get(wind_name) is None and scene.objects.get(f"{name}_trunk") is None:
                names.append((obj, name))
    try:
        if daylight:
            daylight.hide_render = True
        for obj, name in names:
            obj.name = f"{name}_crown"
        yield
    finally:
        for obj, name in names:
            obj.name = name
        if daylight:
            daylight.hide_render = hidden


@contextmanager
def apply_environment(scene, params, assets):
    """Yield JSON-ready resolved settings and status for the requested fields."""
    params = _environment(params)
    if not params.keys() - {"exposure"}:
        yield None
        return
    options = _world_options(params)
    module = _world_environment()
    if module is not None:
        if assets is not None:
            module.common.set_assets(assets)
        # The renderer has already combined the shot and camera-hazard exposure.
        view = scene.view_settings
        exposure = view.exposure
        hazard_exposure = exposure - params.get("exposure", 0)
        try:
            with _scene_inputs(scene):
                applied = module.apply_environment(scene, camera=scene.camera, **options)
                view.exposure += hazard_exposure
                yield {"backend": "world", "settings": applied,
                       "status": dict.fromkeys(params, "done")}
        finally:
            view.exposure = exposure
        return
    with _lighting(scene, options, assets) as applied:
        aliases = {"sun_elev": "sun_elevation_deg", "time_of_day": "preset"}
        supported = applied["settings"].keys() | {"preset", "sky", "exposure"}
        status = {key: "done" if aliases.get(key, key) in supported else "stub" for key in params}
        ignored = sorted(key for key in status if status[key] == "stub")
        yield {**applied, "settings": {**applied["settings"], "exposure": params.get("exposure", 0)},
               "status": status, "ignored": ignored}


@contextmanager
def _lighting(scene, options, assets):
    import bpy
    from mathutils import Vector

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
    if options.get("sky") == "nishita":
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
        yield {"backend": "stand_in", "preset": preset, "settings": settings,
               "sky": "hdri" if image is not None else "procedural"}
    finally:
        scene.world = original_world
        for obj, hidden in suns:
            obj.hide_render = hidden
        bpy.data.objects.remove(sun, do_unlink=True)
        bpy.data.lights.remove(light)
        bpy.data.worlds.remove(world)
