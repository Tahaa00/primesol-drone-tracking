"""Editable world lighting and weather.

Precipitation objects use the fx_ prefix and ID zero. Their Cycles material
is fully transparent, and other ID renderers can hide them by that prefix.
"""

import argparse
import ast
import json
import math
import random
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import forest_layout

PREVIEW_CAMERAS = forest_layout.CAMERAS[:2]
HDRIS = {"noon_grass", "farmland_overcast", "belfast_sunset"}
_TREE = re.compile(r"tree_(\d+)_(?:crown|trunk)")
_TOKENS = re.compile(r'''(?:"(?:\\.|[^"\\])*"|'(?:''|[^'])*'|[^"'#,])+''')
_COMMENT = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:''|[^'])*'|(#)''')
_VOLUME_SETTINGS = {
    "use_volume_custom_range": True,
    "volumetric_start": .1,
    "volumetric_end": 600,
    "volumetric_tile_size": "8",
    "volumetric_samples": 32,
}


def _value(text):
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [_value(item.group()) for item in _TOKENS.finditer(text[1:-1])
                if item.group().strip()]
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1].replace("''", "'")
    if text.startswith('"'):
        return ast.literal_eval(text)
    literals = {"true": True, "false": False, "null": None, "~": None}
    if text.lower() in literals:
        return literals[text.lower()]
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _parse_yaml(text):
    result = {}
    for line in text.splitlines():
        # Quoted strings can contain a literal hash.
        for match in _COMMENT.finditer(line):
            if match.group(1):
                line = line[:match.start()]
                break
        if not line.strip():
            continue
        key, _, value = line.strip().partition(":")
        if line[0].isspace():
            block[key] = _value(value)
        else:
            block = result[key] = {}
    return result


def load_presets(path=None):
    text = Path(path or Path(__file__).with_name("env_presets.yaml")).read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        return _parse_yaml(text)
    return yaml.safe_load(text)


def parse_set(items):
    result = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Expected key=value, got {item!r}")
        result[key.strip()] = _value(value)
    return result


def resolve(preset="noon", **overrides):
    presets = load_presets()
    defaults = presets.pop("defaults")
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}. Valid presets: {', '.join(sorted(presets))}")
    unknown = overrides.keys() - (defaults.keys() | {"time_of_day"})
    if unknown:
        keys = ", ".join(sorted(defaults.keys() | {"time_of_day"}))
        raise ValueError(f"Unknown environment keys: {', '.join(sorted(unknown))}. Valid keys: {keys}")
    params = {**defaults, **presets[preset], **overrides, "time_of_day": preset}
    if params["sky"] not in {"hdri", "nishita"}:
        raise ValueError("sky must be hdri or nishita")
    if params["hdri_name"] not in HDRIS:
        raise ValueError(f"hdri_name must be one of {', '.join(sorted(HDRIS))}")
    if params["weather"] not in {"clear", "haze", "fog", "rain", "snow"}:
        raise ValueError("weather must be clear, haze, fog, rain or snow")
    for key, maximum in (("clouds", 1), ("fog_density", .05), ("rain_intensity", 1),
                         ("wetness", 1), ("snow_intensity", 1)):
        if not 0 <= params[key] <= maximum:
            raise ValueError(f"{key} must be between 0 and {maximum}")
    if not 0 <= params["glare"] <= 1:
        raise ValueError("glare must be between 0 and 1")
    if not isinstance(params["sun_color"], (list, tuple)) or len(params["sun_color"]) != 3:
        raise ValueError("sun_color must have three components")
    if params["sky"] == "hdri" and params["clouds"] > .6 and "hdri_name" not in overrides:
        params["hdri_name"] = "farmland_overcast"
    weather = params["weather"]
    for key, default in {"haze": {"fog_density": .002}, "fog": {"fog_density": .02},
                         "rain": {"rain_intensity": .7, "wetness": .7},
                         "snow": {"snow_intensity": .7}}.get(weather, {}).items():
        if key not in overrides and key not in presets[preset]:
            params[key] = default
    return params


def _hdri(params):
    if common.ASSETS is None:
        common.set_assets(common.asset_root())
    name = params["hdri_name"]
    return common.ASSETS / f"ph_hdri_{name}" / f"{name}_2k.exr"


@lru_cache(maxsize=8)
def _brightest(image_path):
    image = bpy.data.images.load(str(image_path), check_existing=True)
    width, height = image.size
    pixels = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rgb = pixels.reshape(height, width, image.channels)[:, :, :3]
    luminance = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    # Average small blocks, then blur the result across the equirectangular seam.
    step = max(1, width // 512)
    rows, cols = height // step, width // step
    values = luminance[:rows * step, :cols * step].reshape(rows, step, cols, step).mean(axis=(1, 3))
    horizontal = (np.roll(values, 1, axis=1) + 2 * values + np.roll(values, -1, axis=1)) / 4
    padded = np.pad(horizontal, ((1, 1), (0, 0)), mode="edge")
    blurred = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    y, x = np.unravel_index(blurred.argmax(), blurred.shape)
    u, v = (x + .5) * step / width, (y + .5) * step / height
    return (v - .5) * 180, (.5 - u) * 360


def _world(scene, params):
    if scene.world and scene.world.name == "World_test":
        stub = scene.objects.get("Sun_test")
        if stub:
            bpy.data.objects.remove(stub, do_unlink=True)
    scene.world = bpy.data.worlds.get("ENV_World") or bpy.data.worlds.new("ENV_World")
    scene.world.sun_threshold = 0  # Direct lighting is supplied by ENV_Sun.
    tree = scene.world.node_tree
    tree.nodes.clear()
    nodes, links = tree.nodes, tree.links
    output = nodes.new("ShaderNodeOutputWorld")
    background = nodes.new("ShaderNodeBackground")
    links.new(background.outputs[0], output.inputs["Surface"])
    incoming = nodes.new("ShaderNodeTexCoord").outputs["Normal"]
    outward = nodes.new("ShaderNodeVectorMath")
    outward.operation = "SCALE"
    outward.inputs["Scale"].default_value = -1
    links.new(incoming, outward.inputs[0])
    direction = outward.outputs["Vector"]
    if params["sky"] == "hdri":
        path = _hdri(params)
        rotation = nodes.new("ShaderNodeVectorRotate")
        rotation.rotation_type = "Z_AXIS"
        rotation.inputs["Angle"].default_value = -math.radians(params["hdri_rotation_deg"])
        links.new(direction, rotation.inputs["Vector"])
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(path), check_existing=True)
        links.new(rotation.outputs["Vector"], env.inputs["Vector"])
        links.new(env.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = params["hdri_strength"]
        if params["sun_from_hdri"]:
            elevation, azimuth = _brightest(path)
            params["sun_elevation_deg"] = elevation
            params["sun_azimuth_deg"] = (azimuth + params["hdri_rotation_deg"]) % 360
        return

    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(params["sun_elevation_deg"])
    # Blender measures sky azimuth clockwise from +Y. Presets use CCW from +X.
    sky.sun_rotation = math.radians((90 - params["sun_azimuth_deg"]) % 360)
    sky.sun_intensity = params["sun_strength"] / 4
    # The matching Sun lamp supplies direct light in both render engines, so the
    # disc is shown to camera rays only (a second sky node mixed by Is Camera Ray).
    sky.sun_disc = False
    for attribute, key in (("air_density", "air_density"), ("aerosol_density", "dust_density"),
                           ("ozone_density", "ozone_density"), ("altitude", "altitude")):
        setattr(sky, attribute, params[key])
    color = sky.outputs["Color"]
    if params["sun_disc"] and params["sun_strength"] > 0 and params["clouds"] < .5:
        # Procedural disc: Nishita's own disc did not show in EEVEE. Camera rays only.
        el, az = (math.radians(params[k]) for k in ("sun_elevation_deg", "sun_azimuth_deg"))
        sun_vector = nodes.new("ShaderNodeVectorMath")
        sun_vector.operation = "DOT_PRODUCT"
        sun_vector.inputs[1].default_value = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                              math.sin(el))
        links.new(direction, sun_vector.inputs[0])
        radius = math.radians(params["sun_disc_size_deg"]) / 2
        edge = nodes.new("ShaderNodeMapRange")
        edge.clamp = True
        edge.inputs["From Min"].default_value = math.cos(radius * 1.25)
        edge.inputs["From Max"].default_value = math.cos(radius * .9)
        links.new(sun_vector.outputs["Value"], edge.inputs["Value"])
        camera_ray = nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
        mask = nodes.new("ShaderNodeMath")
        mask.operation = "MULTIPLY"
        links.new(edge.outputs["Result"], mask.inputs[0])
        links.new(camera_ray, mask.inputs[1])
        radiance = nodes.new("ShaderNodeVectorMath")
        radiance.operation = "SCALE"
        radiance.inputs[0].default_value = [c * params["sun_disc_gain"] for c in params["sun_color"]]
        links.new(mask.outputs["Value"], radiance.inputs["Scale"])
        add = nodes.new("ShaderNodeMixRGB")
        add.blend_type = "ADD"
        add.inputs[0].default_value = 1
        links.new(color, add.inputs[1])
        links.new(radiance.outputs["Vector"], add.inputs[2])
        color = add.outputs[0]
    if params["clouds"]:
        # A solid cloud deck diffuses the sky gradient and removes its blue cast.
        grey = nodes.new("ShaderNodeRGBToBW")
        links.new(color, grey.inputs[0])
        deck = nodes.new("ShaderNodeMixRGB")
        deck.inputs[0].default_value = .88
        links.new(grey.outputs[0], deck.inputs[1])
        deck.inputs[2].default_value = (1.05, 1.05, 1.05, 1)
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[0].default_value = params["clouds"]
        links.new(color, mix.inputs[1])
        links.new(deck.outputs[0], mix.inputs[2])
        color = mix.outputs[0]
    links.new(color, background.inputs["Color"])
    background.inputs["Strength"].default_value = params["nishita_strength"]


def _sun(scene, params):
    sun = bpy.data.objects.get("ENV_Sun")
    if sun is None:
        light = bpy.data.lights.get("ENV_Sun") or bpy.data.lights.new("ENV_Sun", "SUN")
        sun = bpy.data.objects.new("ENV_Sun", light)
    if sun.name not in scene.objects:
        scene.collection.objects.link(sun)
    sun.data.energy = params["sun_strength"]
    sun.data.color = params["sun_color"]
    sun.data.angle = math.radians(params["sun_angle_deg"])
    elevation, azimuth = (math.radians(params[k]) for k in ("sun_elevation_deg", "sun_azimuth_deg"))
    toward_sun = Vector((math.cos(elevation) * math.cos(azimuth),
                         math.cos(elevation) * math.sin(azimuth), math.sin(elevation)))
    sun.rotation_euler = toward_sun.to_track_quat("Z", "Y").to_euler()
    return sun


def _material(name):
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)


def _replace_mesh(scene, name, vertices=(), faces=()):
    obj = bpy.data.objects.get(name)
    if not vertices:
        if obj:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        return None
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    if obj:
        old = obj.data
        obj.data = mesh
        if not old.users:
            bpy.data.meshes.remove(old)
        mesh.name = name
    else:
        obj = bpy.data.objects.new(name, mesh)
    if obj.name not in scene.objects:
        scene.collection.objects.link(obj)
    return obj


def _fog(scene, density):
    eevee = scene.eevee
    key = "ENV original volume settings"
    if not density:
        _replace_mesh(scene, "ENV_Fog")
        if key in scene:
            for name, value in scene[key].items():
                setattr(eevee, name, value)
            del scene[key]
        return
    vertices = [(x, y, z) for z in (-20, 500) for x, y in
                ((-650, -650), (650, -650), (650, 650), (-650, 650))]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    obj = _replace_mesh(scene, "ENV_Fog", vertices, faces)
    material = _material("ENV_Fog")
    nodes = material.node_tree.nodes
    volume = nodes.get("Principled Volume")
    if volume is None:
        nodes.clear()
        volume = nodes.new("ShaderNodeVolumePrincipled")
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(volume.outputs["Volume"], output.inputs["Volume"])
    volume.inputs["Density"].default_value = density
    obj.data.materials.append(material)
    if key not in scene:
        scene[key] = {name: getattr(eevee, name) for name in _VOLUME_SETTINGS}
    for name, value in _VOLUME_SETTINGS.items():
        setattr(eevee, name, value)


def _follow_active_camera(obj):
    name = "ENV Active Camera"
    group = bpy.data.node_groups.get(name)
    if group is None:
        group = bpy.data.node_groups.new(name, "GeometryNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            group.interface.new_socket(name="Geometry", in_out=direction,
                                       socket_type="NodeSocketGeometry")
        nodes, links = group.nodes, group.links
        camera = nodes.new("GeometryNodeInputActiveCamera")
        info = nodes.new("GeometryNodeObjectInfo")
        info.transform_space = "RELATIVE"
        transform = nodes.new("GeometryNodeTransform")
        links.new(camera.outputs["Active Camera"], info.inputs["Object"])
        links.new(info.outputs["Location"], transform.inputs["Translation"])
        links.new(info.outputs["Rotation"], transform.inputs["Rotation"])
        links.new(nodes.new("NodeGroupInput").outputs["Geometry"], transform.inputs["Geometry"])
        links.new(transform.outputs["Geometry"], nodes.new("NodeGroupOutput").inputs["Geometry"])
    modifier = obj.modifiers.get(name) or obj.modifiers.new(name, "NODES")
    modifier.node_group = group


def _precipitation(scene, name, camera, intensity, snow=False):
    frame_camera = camera if camera is not None else scene.camera
    count = round((420 if snow else 460) * intensity)
    if not count or frame_camera is None:
        _replace_mesh(scene, name)
        return
    frame = frame_camera.data.view_frame(scene=scene)
    x_limit = abs(frame[0].x / frame[0].z)
    y_limit = abs(frame[0].y / frame[0].z)
    randomizer = random.Random(21 if snow else 9)
    vertices, faces = [], []
    for _ in range(count):
        depth = randomizer.uniform(.5, 30 if snow else 13)
        x = randomizer.uniform(-x_limit, x_limit) * depth
        y = randomizer.uniform(-y_limit, y_limit) * depth
        width = depth * randomizer.uniform(.00045, .00115)
        height = width * (1.35 if snow else randomizer.uniform(10, 19))
        slant = randomizer.uniform(.10, .18) * height
        start = len(vertices)
        vertices.extend([(x - width, y, -depth), (x + width, y, -depth),
                         (x + width + slant, y + height, -depth),
                         (x - width + slant, y + height, -depth)])
        faces.append(tuple(range(start, start + 4)))
    obj = _replace_mesh(scene, name, vertices, faces)
    if not snow:
        uv = obj.data.uv_layers.new(name="Streak UV")
        uv.uv.foreach_set("vector", (0, 0, 1, 0, 1, 1, 0, 1) * count)
    obj.parent = camera
    obj.matrix_parent_inverse.identity()
    obj.location = obj.rotation_euler = (0, 0, 0)
    obj.scale = (1, 1, 1)
    if camera is None:
        _follow_active_camera(obj)
    elif modifier := obj.modifiers.get("ENV Active Camera"):
        obj.modifiers.remove(modifier)
    obj.pass_index = 0
    obj.visible_shadow = False
    material = common.simple_material(name, (.86, .92, 1), alpha=.25 if snow else .24)
    material.surface_render_method = "DITHERED"
    tree = material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Emission Color"].default_value = (.78, .84, .91, 1)
    bsdf.inputs["Emission Strength"].default_value = .8 if snow else .55
    tree.nodes["Material Output"].target = "EEVEE"
    if tree.nodes.get("Cycles transparent output") is None:
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        output.name = "Cycles transparent output"
        output.target = "CYCLES"
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        if not snow:
            coords = tree.nodes.new("ShaderNodeTexCoord")
            axes = tree.nodes.new("ShaderNodeSeparateXYZ")
            tree.links.new(coords.outputs["UV"], axes.inputs[0])
            fade = tree.nodes.new("ShaderNodeValToRGB")
            ramp = fade.color_ramp
            ramp.elements[0].color = ramp.elements[1].color = (0, 0, 0, 1)
            ramp.elements.new(.25).color = (.23, .23, .23, 1)
            ramp.elements.new(.72).color = (.16, .16, .16, 1)
            tree.links.new(axes.outputs["Y"], fade.inputs["Fac"])
            tree.links.new(fade.outputs["Color"], bsdf.inputs["Alpha"])
    obj.data.materials.append(material)


def _wetness(wetness):
    for material in bpy.data.materials:
        if not material.name.startswith("M_") or material.node_tree is None:
            continue
        tree = material.node_tree
        # Snapshot only the BSDFs. Restoring links can delete other nodes.
        bsdfs = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]
        for bsdf in bsdfs:
            for setting, factor, kind in (("Base Color", 1 - .38 * wetness, "ShaderNodeMixRGB"),
                                          ("Roughness", 1 - .66 * wetness, "ShaderNodeMath")):
                socket = bsdf.inputs[setting]
                key = f"ENV original {setting}"
                node = socket.links[0].from_node if socket.is_linked else None
                if node and node.get("ENV wetness"):
                    source = node.inputs[1 if setting == "Base Color" else 0].links[0].from_socket
                    tree.nodes.remove(node)
                    tree.links.new(source, socket)
                if key in bsdf:
                    socket.default_value = bsdf[key]
                    del bsdf[key]
                if not wetness:
                    continue
                if socket.is_linked:
                    source = socket.links[0].from_socket
                    node = tree.nodes.new(kind)
                    node["ENV wetness"] = True
                    if setting == "Base Color":
                        node.blend_type = "MULTIPLY"
                        node.inputs[0].default_value = 1
                        tree.links.new(source, node.inputs[1])
                        node.inputs[2].default_value = (factor, factor, factor, 1)
                    else:
                        node.operation = "MULTIPLY"
                        tree.links.new(source, node.inputs[0])
                        node.inputs[1].default_value = factor
                    tree.links.new(node.outputs[0], socket)
                elif setting == "Base Color":
                    original = list(socket.default_value)
                    bsdf[key] = original
                    socket.default_value = (*[value * factor for value in original[:3]], original[3])
                else:
                    bsdf[key] = socket.default_value
                    socket.default_value *= factor


def _wind(scene, amplitude, frequency):
    fps = scene.render.fps / scene.render.fps_base
    speed = math.tau * frequency / fps
    for obj in scene.objects:
        match = _TREE.fullmatch(obj.name)
        if not match:
            continue
        path = "delta_rotation_euler"
        key = "ENV original sway"
        if key in obj:
            original = obj[key]
            for axis in (0, 1):
                obj.driver_remove(path, axis)
            obj.rotation_mode = original["mode"]
            obj.delta_rotation_euler = original["delta"]
            del obj[key]
        if not amplitude:
            continue
        obj[key] = {"mode": obj.rotation_mode, "delta": list(obj.delta_rotation_euler)}
        if obj.rotation_mode in {"QUATERNION", "AXIS_ANGLE"}:
            obj.rotation_mode = "XYZ"
            obj.delta_rotation_euler = obj.delta_rotation_quaternion.to_euler()
        original = tuple(obj.delta_rotation_euler[:2])
        phase = math.tau * (int(match[1]) * .61803398875 % 1)
        for axis, gain in enumerate((1, .65)):
            driver = obj.driver_add(path, axis).driver
            driver.expression = (f"{original[axis]}+{math.radians(amplitude) * gain}*"
                                 f"sin(frame*{speed}+{phase + axis * math.pi / 2})")


def _camera_view(scene, camera):
    """Return (yaw_deg, pitch_deg) of the camera, yaw 0 = +X, CCW positive."""
    camera = camera if camera is not None else scene.camera
    if camera is None:
        return None
    forward = camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    yaw = camera.get("yaw_deg")
    if yaw is None:
        yaw = math.degrees(math.atan2(forward.y, forward.x))
    return float(yaw), math.degrees(math.asin(max(-1, min(1, forward.z))))


def _wrap(angle):
    return (angle + 180) % 360 - 180


def resolve_sun(scene, params, camera=None):
    """Turn sun_rel_* keys into absolute angles and record both in params["sun_resolved"].

    sun_rel_azimuth_deg is measured from the camera view direction (CCW, so 90 = left).
    sun_rel_elevation_deg is the sun's elevation above the horizon; a value equal to the
    camera pitch puts the sun in the vertical centre of the frame.
    """
    camera = camera if camera is not None else scene.camera
    view = _camera_view(scene, camera)
    rel_az, rel_el = params["sun_rel_azimuth_deg"], params["sun_rel_elevation_deg"]
    if rel_az is not None:
        if view is None:
            raise ValueError("sun_rel_azimuth_deg needs a camera")
        params["sun_azimuth_deg"] = (view[0] + rel_az) % 360
    if rel_el is not None:
        params["sun_elevation_deg"] = rel_el
    info = {"mode": "camera_relative" if rel_az is not None else "absolute",
            "sun_azimuth_deg": params["sun_azimuth_deg"],
            "sun_elevation_deg": params["sun_elevation_deg"]}
    params["into_sun"] = False
    if view is not None:
        yaw, pitch = view
        d_az = _wrap(params["sun_azimuth_deg"] - yaw)
        d_el = params["sun_elevation_deg"] - pitch
        half_h = math.degrees(camera.data.angle_x) / 2
        half_v = math.degrees(math.atan(math.tan(camera.data.angle_x / 2) *
                                        scene.render.resolution_y / scene.render.resolution_x))
        info.update(camera=camera.name, camera_yaw_deg=yaw, camera_pitch_deg=pitch,
                    sun_rel_azimuth_deg=d_az % 360, sun_rel_elevation_vs_pitch_deg=d_el,
                    sun_in_frame=abs(d_az) < half_h and abs(d_el) < half_v)
        params["into_sun"] = abs(d_az) < half_h + 12 and abs(d_el) < half_v + 12
    params["sun_resolved"] = info


def _glare(scene, params):
    """RGB-only glare through the compositor. The ID pass builds its own node group."""
    name = "ENV Glare"
    group = bpy.data.node_groups.get(name)
    if scene.compositing_node_group is group:
        scene.compositing_node_group = None
    if group is not None:
        bpy.data.node_groups.remove(group)
    strength = params["glare"]
    if strength <= 0:
        return
    sun_visible = params["into_sun"] and params["sun_strength"] > 0
    group = bpy.data.node_groups.new(name, "CompositorNodeTree")
    group.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    render = group.nodes.new("CompositorNodeRLayers")
    output = group.nodes.new("NodeGroupOutput")
    image = render.outputs["Image"]
    stages = [("Fog Glow", strength * (1.8 if sun_visible else .3))]
    if params["lens_flare"] and sun_visible:
        stages.append(("Streaks", strength * .8))
    for kind, amount in stages:
        node = group.nodes.new("CompositorNodeGlare")
        node.inputs["Type"].default_value = kind
        node.inputs["Quality"].default_value = "Medium"
        node.inputs["Highlights Threshold"].default_value = 1.0
        node.inputs["Highlights Smoothness"].default_value = .1
        node.inputs["Strength"].default_value = min(amount, 1.0)
        node.inputs["Size"].default_value = .5
        if kind == "Streaks":
            node.inputs["Streaks"].default_value = 6
            node.inputs["Streaks Angle"].default_value = math.radians(20)
            node.inputs["Fade"].default_value = .8
        group.links.new(image, node.inputs["Image"])
        image = node.outputs["Image"]
    group.links.new(image, output.inputs[0])
    scene.compositing_node_group = group
    scene.render.use_compositing = True


def apply_environment(scene, preset="noon", *, camera=None, **overrides):
    """Apply a complete setting and return the JSON-ready resolved parameters."""
    params = resolve(preset, **overrides)
    resolve_sun(scene, params, camera)
    _world(scene, params)
    if params["sky"] == "hdri":
        params["sun_resolved"].update(sun_azimuth_deg=params["sun_azimuth_deg"],
                                      sun_elevation_deg=params["sun_elevation_deg"])
    _sun(scene, params)
    _glare(scene, params)
    _fog(scene, params["fog_density"])
    for legacy_name in ("ENV_Rain", "ENV_Snow"):
        _replace_mesh(scene, legacy_name)
    _precipitation(scene, "fx_rain", camera, params["rain_intensity"])
    _precipitation(scene, "fx_snow", camera, params["snow_intensity"], snow=True)
    _wetness(params["wetness"])
    _wind(scene, params["wind_sway_deg"], params["wind_freq_hz"])
    view = scene.view_settings
    view.view_transform = params["view_transform"]
    view.look = params["look"]
    exposure = params["exposure"]
    if params["auto_exposure_into_sun"] and params["into_sun"]:
        exposure -= 1.0
    params["exposure_effective"] = exposure
    view.exposure = exposure
    view.use_white_balance = params["white_balance_k"] != 6500
    view.white_balance_temperature = params["white_balance_k"]
    view.white_balance_tint = 0
    return params


def write_conditions(path, params):
    data = dict(params, blender_version=bpy.app.version_string)
    if data["sky"] == "hdri":
        data["hdri_file"] = f"{data['hdri_name']}_2k.exr"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build(reg):
    apply_environment(reg.scene, "noon")
    reg.add(reg.scene.objects["ENV_Sun"], "sun", "see_through", source="procedural",
            collection="Environment")


def _proof_scene(scene):
    bpy.ops.mesh.primitive_plane_add(size=400)
    bpy.context.object.data.materials.append(common.pbr_material("grass"))
    for distance, y in ((20, -6.5), (60, 17)):
        x = math.sqrt(distance ** 2 - y ** 2)
        bpy.ops.mesh.primitive_cube_add(size=6, location=(x, y, 3))
        bpy.context.object.data.materials.append(common.pbr_material("plaster_white"))
    tree_objects = common.import_gltf(common.ASSETS / "ph_tree_island_tree_02" / "island_tree_02_1k.gltf")
    corners = [obj.matrix_world @ Vector(corner) for obj in tree_objects
               if obj.type == "MESH" for corner in obj.bound_box]
    bottom, top = min(v.z for v in corners), max(v.z for v in corners)
    scale = 10 / (top - bottom)
    offset = Vector((math.sqrt(15 ** 2 - 2.5 ** 2), 2.5, -bottom * scale))
    for obj in tree_objects:
        common.make_dithered(obj)
        if obj.parent is None:
            obj.location = obj.location * scale + offset
            obj.scale *= scale
    scene.camera = common.make_camera("proof_camera", 0, 0, -10, 10)


def _contact_sheet(paths, destination):
    pixels = None
    for index, path in enumerate(paths):
        image = bpy.data.images.load(str(path), check_existing=False)
        width, height = image.size
        buffer = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        tile = buffer.reshape(height, width, 4)[::2, ::2]
        h, w, _ = tile.shape
        if pixels is None:
            pixels = np.empty((2 * h, 3 * w, 4), dtype=np.float32)
        row, col = 1 - index // 3, index % 3
        pixels[row * h:(row + 1) * h, col * w:(col + 1) * w] = tile
        bpy.data.images.remove(image)
    sheet = bpy.data.images.new("ENV_Contact", pixels.shape[1], pixels.shape[0], alpha=False)
    sheet.pixels.foreach_set(pixels.ravel())
    sheet.file_format = "JPEG"
    sheet.filepath_raw = str(destination)
    sheet.save()
    bpy.data.images.remove(sheet)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets")
    args = parser.parse_args(common.script_args())
    preset_file = Path(__file__).with_name("env_presets.yaml")
    assert _parse_yaml(preset_file.read_text(encoding="utf-8")) == load_presets()
    assert parse_set(["fog_density=0.02", "sun_from_hdri=true", "sun_color=[1, .5, .2]",
                      "sky=nishita", "exposure=1"]) == {
                          "fog_density": .02, "sun_from_hdri": True, "sun_color": [1, .5, .2],
                          "sky": "nishita", "exposure": 1}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    common.set_assets(common.asset_root(args.assets))
    scene = bpy.context.scene
    common.setup_render(scene, res_scale=.5, samples=16)
    _proof_scene(scene)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("noon", "overcast", "dusk", "golden_hour", "fog", "rain"):
        t0 = time.perf_counter()
        params = apply_environment(scene, name)
        path = out / f"env_{name}.jpg"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        write_conditions(out / f"conditions_{name}.json", params)
        paths.append(path)
        print(f"ENV {name}: {time.perf_counter() - t0:.2f}s", flush=True)
    _contact_sheet(paths, out / "env_contact.jpg")


if __name__ == "__main__":
    _main()
