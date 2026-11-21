"""Render depth-tested object IDs and isolated, pixel-aligned drone silhouettes."""

import math
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np

from synth3d.labels import Visibility, silhouette_camera, visible_box


def fixed_threads(scene):
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8


def workbench(scene):
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.render_aa = 'OFF'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.color_type = 'MATERIAL'
    shading.show_shadows = False
    shading.show_cavity = False
    shading.show_object_outline = False


def _render_pixels(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    image = bpy.data.images.load(str(path))
    try:
        width, height = image.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)[::-1]
    finally:
        bpy.data.images.remove(image)
        path.unlink()


def _camera(scene):
    data = bpy.data.cameras.new(scene.name)
    data.sensor_fit = 'HORIZONTAL'
    camera = bpy.data.objects.new(scene.name, data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def _program(material, code):
    """Keep the original alpha computation and replace lighting with an ID."""
    shader = None
    if material and material.node_tree:
        shader = next((node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    uses_alpha = shader is not None and shader.inputs["Alpha"].is_linked
    mask = material.copy() if uses_alpha else bpy.data.materials.new("Mask")
    if not mask.node_tree:
        mask.use_nodes = True
    mask.surface_render_method = 'DITHERED'
    nodes, links = mask.node_tree.nodes, mask.node_tree.links
    alpha = None
    if uses_alpha:
        alpha = nodes[shader.name].inputs["Alpha"].links[0].from_socket
    emission = nodes.new('ShaderNodeEmission')
    emission.inputs["Color"].default_value = (code, 1, 0, 1)
    output = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL'), None)
    if output is None:
        output = nodes.new('ShaderNodeOutputMaterial')
    result = emission.outputs[0]
    if alpha is not None:
        mix = nodes.new('ShaderNodeMixShader')
        clear = nodes.new('ShaderNodeBsdfTransparent')
        links.new(alpha, mix.inputs[0])
        links.new(clear.outputs[0], mix.inputs[1])
        links.new(result, mix.inputs[2])
        result = mix.outputs[0]
    links.new(result, output.inputs["Surface"])
    # Remove the disconnected beauty graph. Alpha texture/UV nodes stay linked.
    used, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node not in used:
            used.add(node)
            pending.extend(link.from_node for pin in node.inputs for link in pin.links)
    for node in list(nodes):
        if node not in used:
            nodes.remove(node)
    return mask


class MaskRenderer:
    """Reuse the light-free EEVEE scene and solo Workbench scene across clips."""

    def __init__(self, scene, directory):
        self.source = scene
        self.directory = Path(directory)
        self.indices, self.programs = {}, {}
        self.visible_scene = bpy.data.scenes.new("Depth-tested IDs")
        visible = self.visible_scene
        fixed_threads(visible)
        visible.render.engine = 'BLENDER_EEVEE'
        visible.eevee.taa_render_samples = 1
        visible.eevee.use_raytracing = False
        visible.render.image_settings.file_format = 'OPEN_EXR'
        visible.render.image_settings.color_depth = '32'
        visible.render.image_settings.color_mode = 'RGB'
        visible.view_settings.view_transform = 'Raw'
        visible.world = bpy.data.worlds.new("Mask black")
        visible.world.color = (0, 0, 0)
        # Render directly to EXR. The green channel captures coverage, so
        # background edges can't turn a fractional red channel into a new ID.
        visible.render.film_transparent = True
        _camera(visible)

        self.solo = bpy.data.scenes.new("Solo silhouette")
        solo = self.solo
        fixed_threads(solo)
        workbench(solo)
        solo.display.shading.light = 'FLAT'
        solo.render.film_transparent = True
        solo.render.image_settings.file_format = 'PNG'
        solo.render.image_settings.color_mode = 'RGBA'
        solo.view_settings.view_transform = 'Raw'
        _camera(solo)
        self.solo_collection = bpy.data.collections.new("Solo drone")
        solo.collection.children.link(self.solo_collection)

        self.static = {obj: self._proxy(obj, obj.get("synth_occluder", obj.name), animated=False)
                       for obj in scene.objects if obj.type == 'MESH'}

    def _proxy(self, obj, name, *, animated):
        if name not in self.indices:
            self.indices[name] = len(self.indices) + 1
        code = self.indices[name]
        proxy = obj.copy()
        self.visible_scene.collection.objects.link(proxy)
        if not animated:
            proxy.parent = None
            proxy.matrix_world = obj.matrix_world.copy()
        if not proxy.material_slots:
            proxy.data = obj.data.copy()
            proxy.data.materials.append(bpy.data.materials.new("Opaque"))
        for slot in proxy.material_slots:
            source = slot.material
            shader = (next((n for n in source.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
                      if source and source.node_tree else None)
            key = (source if shader and shader.inputs["Alpha"].is_linked else None, code)
            if key not in self.programs:
                self.programs[key] = _program(key[0], code)
            slot.link = 'OBJECT'
            slot.material = self.programs[key]
        return proxy

    def start_clip(self, drones, distractors):
        for source, proxy in self.static.items():
            proxy.hide_render = source.hide_render
        self.ids, self.corners, self.dynamic = {}, {}, []
        roots = {**{f"drone_{track_id}": root for track_id, root in drones.items()}, **distractors}
        self.roots = list(roots.values())
        for name, root in roots.items():
            self.visible_scene.collection.objects.link(root)
            parts = [part for part in root.children_recursive if part.type == 'MESH' and not part.hide_render]
            self.dynamic.extend(self._proxy(part, name, animated=True) for part in parts)
            if name.startswith("drone_"):
                track_id = int(name.removeprefix("drone_"))
                self.ids[track_id] = self.indices[name]
                inverse = root.matrix_world.inverted()
                self.corners[track_id] = [inverse @ part.matrix_world @ Vector(point)
                                          for part in parts for point in part.bound_box]

    def end_clip(self):
        for obj in self.dynamic:
            bpy.data.objects.remove(obj, do_unlink=True)
        for root in self.roots:
            self.visible_scene.collection.objects.unlink(root)

    def _window(self, track_id, root, width, height):
        camera = self.source.camera
        transform = camera.matrix_world.inverted() @ root.matrix_world
        coords = np.array([transform @ point for point in self.corners[track_id]])
        depth = -coords[:, 2]
        if depth.max() <= camera.data.clip_start or depth.min() >= camera.data.clip_end:
            return None
        # Near-plane intersections can project far past the visible image.
        depth = np.maximum(camera.data.clip_start, depth)
        focal = camera.data.lens / camera.data.sensor_width * width
        x = width / 2 + focal * coords[:, 0] / depth
        y = height / 2 - focal * coords[:, 1] / depth
        left, top = math.floor(x.min()) - 3, math.floor(y.min()) - 3
        right, bottom = math.ceil(x.max()) + 3, math.ceil(y.max()) + 3
        if left >= width or top >= height or right <= 0 or bottom <= 0:
            return None
        if (right - left) * (bottom - top) > 16_000_000:
            raise ValueError("A drone is too close to the camera for a full silhouette")
        return left, top, right - left, bottom - top

    def _set_camera(self, scene, window, width, height, frame):
        source = self.source.camera
        scene.frame_set(frame)
        camera = scene.camera
        camera.matrix_world = source.matrix_world.copy()
        camera.data.sensor_width = source.data.sensor_width
        camera.data.clip_start, camera.data.clip_end = source.data.clip_start, source.data.clip_end
        camera.data.lens, camera.data.shift_x, camera.data.shift_y = silhouette_camera(
            source.data.lens, width, height, window)
        scene.render.resolution_x, scene.render.resolution_y = window[2:]

    def _solo_pixels(self, root, window, width, height, frame):
        self._set_camera(self.solo, window, width, height, frame)
        parts = [root, *(part for part in root.children_recursive if not part.hide_render)]
        for part in parts:
            self.solo_collection.objects.link(part)
        try:
            return _render_pixels(self.solo, self.directory / "solo.png")[..., 3] > .5
        finally:
            for part in parts:
                self.solo_collection.objects.unlink(part)

    def _visible_pixels(self, windows, width, height, frame):
        ids = np.zeros((height, width), dtype=np.int32)
        if not windows:
            return ids
        left = max(0, min(x for x, y, w, h in windows))
        top = max(0, min(y for x, y, w, h in windows))
        right = min(width, max(x + w for x, y, w, h in windows))
        bottom = min(height, max(y + h for x, y, w, h in windows))
        # Blender's render buffer has a four-pixel lower bound.
        left, top = min(left, width - 4), min(top, height - 4)
        right, bottom = max(left + 4, right), max(top + 4, bottom)
        self._set_camera(self.visible_scene, (left, top, right - left, bottom - top), width, height, frame)
        pixels = _render_pixels(self.visible_scene, self.directory / "visible.exr")
        coverage = pixels[..., 1]
        code = np.rint(pixels[..., 0] / np.maximum(coverage, 1e-8)).astype(np.int32)
        ids[top:bottom, left:right] = np.where(coverage > .5, code, 0)
        return ids

    def frame(self, drones, frame, width, height):
        windows = {track_id: self._window(track_id, root, width, height)
                   for track_id, root in drones.items()}
        visible = self._visible_pixels([w for w in windows.values() if w], width, height, frame)
        boxes, observations = [], []
        names = {value: name for name, value in self.indices.items()}
        for track_id, root in drones.items():
            window = windows[track_id]
            if window is None:
                observations.append(Visibility(frame, track_id, 0, 0))
                continue
            left, top, w, h = window
            raw = self._solo_pixels(root, window, width, height, frame)
            x, y = max(left, 0), max(top, 0)
            right, bottom = min(left + w, width), min(top + h, height)
            cropped = raw[y - top:bottom - top, x - left:right - left]
            front = visible[y:bottom, x:right]
            code = self.ids[track_id]
            full, in_frame = int(raw.sum()), int(cropped.sum())
            box, fraction = visible_box(visible, code, full, output_id=track_id)
            if box:
                boxes.append(box)
            occluder = None
            if not fraction and in_frame:
                blocking = front[cropped & (front != code) & (front != 0)]
                if blocking.size:
                    occluder = names.get(int(np.bincount(blocking).argmax()))
            observations.append(Visibility(frame, track_id, fraction, in_frame / full if full else 0, occluder))
        return boxes, observations
