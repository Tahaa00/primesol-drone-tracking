"""Render-only shot factors. Masks reuse the animated camera and occluders."""

import json
import math
import os
from pathlib import Path
from random import Random
import shutil
import subprocess

import bpy
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from synth3d.build_base_scene import box, mesh
from synth3d.drone_model import _material
from synth3d.labels import Box
from synth3d.masks import MaskRenderer
from synth3d.shot_schema import LENS_ALIASES


class ShotMaskRenderer(MaskRenderer):
    """Save cropped visible masks for the RGB post pass when rolling shutter is active."""

    capture_post_fx = False

    def _visible_pixels(self, windows, width, height, frame):
        visible = super()._visible_pixels(windows, width, height, frame)
        if self.capture_post_fx:
            payload = {}
            for track_id, code in self.ids.items():
                y, x = np.nonzero(visible == code)
                if x.size:
                    left, top = int(x.min()), int(y.min())
                    payload[f"xy_{track_id}"] = (left, top)
                    payload[str(track_id)] = visible[top:y.max() + 1, left:x.max() + 1] == code
            np.savez_compressed(self.directory / f"{frame:06d}.npz", **payload)
        return visible

    def post_process(self, clip, frames, boxes):
        camera = clip["camera_settings"]
        if not (camera["lens_dirt"] or camera["lens_drops"] or self.capture_post_fx):
            return []
        interpreter = os.environ.get("SYNTH3D_POST_FX_PYTHON") or shutil.which("python3") or shutil.which("python")
        if not interpreter:
            raise ValueError("Lens effects and rolling shutter require Python with numpy and opencv-python")
        job = self.directory / "post_fx.json"
        job.write_text(json.dumps({
            "camera": camera, "seed": clip["seed"], "step_s": clip["sample_step_s"], "frames": str(frames),
            "boxes": {frame: [vars(box) for box in items] for frame, items in boxes.items()},
            "masks": str(self.directory) if self.capture_post_fx else None,
        }), encoding="utf-8")
        subprocess.run([interpreter, "-m", "synth3d.post_fx", str(job.resolve())],
                       cwd=Path(__file__).resolve().parents[1], check=True)
        result = json.loads(job.read_text(encoding="utf-8"))
        boxes.update({int(frame): [Box(**box) for box in items] for frame, items in result["boxes"].items()})
        return result["lens_occlusion"]


def shot_camera(scene, clip):
    source = scene.objects[clip["blender_camera"]]
    camera = source.copy()
    camera.data = source.data.copy()
    camera.animation_data_clear()
    camera.parent = None
    camera.constraints.clear()
    scene.collection.objects.link(camera)
    scene.camera = camera
    projection = clip["projection"]
    camera.location = projection["position"]
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.lens = camera.data.sensor_width / (2 * math.tan(math.radians(projection["hfov_deg"]) / 2))
    camera.data.shift_x = camera.data.shift_y = 0
    camera.rotation_mode = 'QUATERNION'
    axes = Matrix((projection["right"], projection["up"], [-v for v in projection["forward"]]))
    base = axes.transposed().to_quaternion()
    settings = clip["camera_settings"]
    shake = clip["hazards"]["shake"]
    if settings["pan"] or settings["tilt"] or shake:
        rng = Random(f"{clip['seed']}:camera")
        yaw_phase, pitch_phase = (rng.uniform(0, math.tau) for _ in range(2))
        for frame in range(clip["n_frames"] + 2):
            t = min(clip["seconds"], max(0, (frame - 1) * clip["sample_step_s"]))
            phase = t / clip["seconds"]
            yaw = settings["pan"] * phase + shake * math.sin(31 * t + yaw_phase)
            pitch = settings["tilt"] * phase + shake * math.sin(43 * t + pitch_phase)
            camera.rotation_quaternion = (Quaternion((0, 0, 1), math.radians(yaw))
                                          @ base @ Quaternion((1, 0, 0), math.radians(pitch)))
            camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    else:
        camera.rotation_quaternion = base
    return source, camera


def hold_until_start(root, first_frame):
    if first_frame < 2:
        return
    animation = root.animation_data
    curves = action_get_channelbag_for_slot(animation.action, animation.action_slot).fcurves
    for curve in curves:
        if curve.data_path == "location":
            curve.keyframe_points[first_frame - 1].interpolation = 'CONSTANT'


def paint(root, colour):
    if colour is None:
        return []
    replacements = {}
    for part in root.children_recursive:
        for slot in part.material_slots:
            original = slot.material
            if original is None:
                continue
            if original not in replacements:
                material = original.copy()
                material.diffuse_color = (*colour, 1)
                if material.node_tree:
                    for shader in material.node_tree.nodes:
                        if shader.type == 'BSDF_PRINCIPLED':
                            pin = shader.inputs["Base Color"]
                            for link in list(pin.links):
                                material.node_tree.links.remove(link)
                            pin.default_value = (*colour, 1)
                replacements[original] = material
            slot.link = 'OBJECT'
            slot.material = replacements[original]
    return list(replacements.values())


def _root(scene, name):
    root = bpy.data.objects.new(name, None)
    scene.collection.objects.link(root)
    return root


def traffic_meshes(scene, track, clip):
    name, kind, size = track["id"], track["kind"], track["size"]
    colour = {"leaf": (.25, .28, .059), "plastic_bag": (.73, .77, .75)}.get(kind, (.065, .060, .046))
    material = _material(name, colour, .8)
    root = _root(scene, name)
    if kind in {"leaf", "plastic_bag"}:
        vertices = [(0, -.55, 0), (-.50, .05, 0), (-.32, .46, .08), (.03, .53, -.05),
                    (.48, .38, .10), (.43, -.14, 0), (0, .08, .20)]
        if kind == "leaf":
            vertices = [(x * .59, y, z * .4) for x, y, z in vertices]
        part = mesh(name, [tuple(size * v for v in point) for point in vertices],
                    [(6, i, (i + 1) % 6) for i in range(6)], material)
        part.parent = root
        for frame in range(clip["n_frames"] + 2):
            t = frame * clip["sample_step_s"]
            part.rotation_euler = (2 * t, math.sin(t * 8), -3 * t)
            part.keyframe_insert(data_path="rotation_euler", frame=frame)
    else:
        body = box(name, (0, 0, 0), (.12 * size, .40 * size, .10 * size), material)
        body.parent = root
        for side in (-1, 1):
            wing = mesh(name, [(0, .16 * size, 0), (side * .50 * size, -.05 * size, 0),
                               (side * .10 * size, -.15 * size, 0)], [(0, 1, 2)], material)
            wing.parent = root
            if kind != "aircraft":
                rate = {"gull": 2.4, "sparrow": 10, "pigeon": 5}.get(track["species"], 8)
                for frame in range(clip["n_frames"] + 2):
                    t = (frame - 1) * clip["sample_step_s"]
                    wing.rotation_euler.y = side * math.sin(math.tau * rate * t) * .7
                    wing.keyframe_insert(data_path="rotation_euler", frame=frame)
    return root


def placed_obstacles(scene, entries):
    result = {}
    if not entries:
        return result
    bark = _material("Obstacle timber", (.18, .10, .045), .9)
    green = _material("Obstacle foliage", (.095, .22, .07), .95)
    for item in entries:
        name, height = item["id"], item["height"]
        root = _root(scene, name)
        root.location = (item["x"], item["y"], 0)
        kind = item["kind"]
        if kind == "power_line":
            parts = [box(name, (0, 0, height), (12, .035, .035), bark)]
        else:
            parts = [box(name, (0, 0, height / 2), (.22, .22, height), bark)]
            if kind == "tree":
                radius = height * .33
                vertices = [(radius * math.cos(i * math.tau / 8), radius * math.sin(i * math.tau / 8),
                             .61 * height) for i in range(8)]
                vertices += [(0, 0, .28 * height), (0, 0, height)]
                faces = [(tip, i, (i + 1) % 8) for tip in (8, 9) for i in range(8)]
                parts.append(mesh(name, vertices, faces, green))
        for part in parts:
            part.parent = root
        result[name] = root
    return result


def toggle_occluders(scene, toggles):
    previous, matched = {}, set()
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        name = obj.get("synth_occluder")
        ancestor = obj
        while name not in toggles and ancestor is not None:
            name = ancestor.name
            ancestor = ancestor.parent
        if name not in toggles:
            continue
        previous[obj] = obj.hide_render
        obj.hide_render = not toggles[name]
        matched.add(name)
    return previous, sorted(toggles.keys() - matched)


def stub_report(clip, applied_env, missing, *, preview, post_fx_done=False):
    stub = {f"rain.{field}": "stub" for field in clip["rain"]}
    status = "done" if post_fx_done else "stub"
    stub.update({f"camera.{field}": status for field in (*LENS_ALIASES, "readout_ms")})
    stub.update({f"hazards.{field}": status for field in LENS_ALIASES.values()})
    if preview and clip["hazards"]["motion_blur"]:
        stub["hazards.motion_blur"] = "stub"
        stub["hazards.shutter"] = "stub"
    if applied_env is None or applied_env["backend"] != "world":
        stub.update({f"env.{field}": "stub" for field in
                     ("clouds", "fog", "fog_density", "haze", "wind", "tree_sway", "sun_from_hdri")})
    elif applied_env.get("ignored"):
        stub.update({f"env.{field}": "stub" for field in applied_env["ignored"]})
    stub.update({f"obstacles.toggle.{name}": "stub" for name in missing})
    return stub
