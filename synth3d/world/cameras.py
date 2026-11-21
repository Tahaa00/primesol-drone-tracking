"""Layout cameras for the world (village or forest) (Blender 5.2, headless).

Cameras come from ``layout.CAMERAS`` (yaw/pitch convention in layout.py: yaw 0 = +X,
counter-clockwise; pitch positive = up). They are linked into the "Cameras"
collection and are NOT registered with ``reg.add``: cameras are not occluders.
``camera_manifest`` lists, per camera, the registered occluders whose world-space
bounding-box centre lies inside the frame.
"""

import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

import common
import layout

LAYOUT = layout  # build_world sets this to forest_layout for the forest world

PREVIEW_CAMERAS = []


def look_dir(yaw_deg, pitch_deg):
    """Unit view vector for a yaw/pitch pair (same convention as common.camera_rotation)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    return Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))


def build(reg):
    scene = reg.scene
    coll = reg.collection("Cameras")
    first = None
    for c in LAYOUT.CAMERAS:
        cam = common.make_camera(c["name"], c["x"], c["y"], c["yaw"], c["pitch"], z=c.get("z"))
        for old in list(cam.users_collection):
            old.objects.unlink(cam)
        coll.objects.link(cam)
        cam["yaw_deg"] = float(c["yaw"])
        cam["pitch_deg"] = float(c["pitch"])
        cam["roll_deg"] = 0.0
        cam["hfov_deg"] = float(LAYOUT.HFOV_DEG)
        cam["description"] = c["description"]
        if first is None:
            first = cam
    scene.camera = first
    bpy.context.view_layer.update()


def camera_manifest(reg, max_dist=120.0):
    """{camera name: entry} for every camera object in "Cameras"."""
    scene = reg.scene
    bpy.context.view_layer.update()
    cams = sorted((o for o in reg.collection("Cameras").objects if o.type == 'CAMERA'), key=lambda o: o.name)

    # World-space bbox centre of every non-ground occluder.
    occluders = []
    for name, rec in reg.records.items():
        if rec["occlusion"] == "ground":
            continue
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        centre = sum((Vector(corner) for corner in obj.bound_box), Vector()) / 8.0
        occluders.append((name, obj.matrix_world @ centre))

    fx_px = round((LAYOUT.RESOLUTION[0] / 2) / math.tan(math.radians(LAYOUT.HFOV_DEG / 2)), 1)
    out = {}
    for cam in cams:
        seen = []
        for name, point in occluders:
            ndc = world_to_camera_view(scene, cam, point)
            if 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0 and 0.0 <= ndc.z <= max_dist:
                seen.append((ndc.z, name))
        seen.sort()
        loc = cam.matrix_world.translation
        out[cam.name] = {
            "position": [round(v, 3) for v in loc],
            "yaw_deg": cam.get("yaw_deg", 0.0),
            "pitch_deg": cam.get("pitch_deg", 0.0),
            "roll_deg": cam.get("roll_deg", 0.0),
            "hfov_deg": cam.get("hfov_deg", LAYOUT.HFOV_DEG),
            "resolution": list(LAYOUT.RESOLUTION),
            "fx_px": fx_px,
            "blender_object": cam.name,
            "description": cam.get("description", ""),
            "occluders_in_view": [name for _, name in seen],
        }
    return out
