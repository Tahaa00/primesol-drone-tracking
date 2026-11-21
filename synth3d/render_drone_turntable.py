"""Render 512-pixel views into a 4-by-2 contact sheet per drone.

Run with blender -b -P synth3d/render_drone_turntable.py -- --out runs/synth3d/drones
"""

import argparse
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from uuid import uuid4

import bpy
import gpu
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drone_model import build_drone, set_prop_blur


_TILE = 512
_COLUMNS = 4
_VIEWS = (  # azimuth from nose, elevation, rotor exposure
    (28, 22, False), (95, 6, False), (152, 33, False), (300, 62, False),
    (8, -24, False), (58, -47, False), (162, -79, False), (298, -49, True),
)


def _aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def _light(scene, name, position, scale, power, size, color):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = power * scale ** 2
    data.shape = 'DISK'
    data.size = size * scale
    data.color = color
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = Vector(position) * scale
    _aim(obj, (0, 0, 0))


def _setup(radius):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 32
    scene.render.resolution_x = scene.render.resolution_y = _TILE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    data = bpy.data.cameras.new('Turntable')
    data.lens = 53
    data.clip_start = .005
    camera = bpy.data.objects.new('Turntable', data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    _light(scene, 'Sunlit sky', (-2, 3, 4), radius, 410, 3, (1.0, .92, .83))
    _light(scene, 'Skylight', (2, -3, 2), radius, 290, 4, (.76, .87, 1.0))
    _light(scene, 'Ground bounce', (1, 2, -3), radius, 145, 3, (.83, .90, 1.0))
    return scene, camera


def _position(camera, radius, azimuth, elevation):
    azimuth, elevation = math.radians(azimuth), math.radians(elevation)
    camera.location = radius * 3.75 * Vector((math.sin(azimuth) * math.cos(elevation),
                                             math.cos(azimuth) * math.cos(elevation),
                                             math.sin(elevation)))
    _aim(camera, (0, 0, 0))


def _sky():
    # Blender's byte image buffers are ordered from the bottom row up.
    height = np.linspace(0, 1, _TILE, dtype=np.float32)[:, None, None]
    low = np.array((.84, .89, .94), dtype=np.float32)
    high = np.array((.46, .66, .83), dtype=np.float32)
    return low + height * (high - low)


def _linear_srgb(value):
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def _over_sky(path, sky):
    image = bpy.data.images.load(str(path), check_existing=False)
    rgba = np.empty((_TILE, _TILE, 4), dtype=np.float32)
    image.pixels.foreach_get(rgba.ravel())
    bpy.data.images.remove(image)
    alpha = rgba[..., 3:]
    rgb = rgba[..., :3]
    # Blend in linear light even though the PNG stores display-space sRGB.
    composite = _linear_srgb(rgb) * alpha + _linear_srgb(sky) * (1 - alpha)
    return np.where(composite <= .0031308, composite * 12.92, 1.055 * composite ** (1 / 2.4) - .055)


def _render_sheet(kind, seed, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    drone = build_drone(kind, seed)
    radius = 0
    triangles = 0
    for part in drone.children:
        part.data.calc_loop_triangles()
        triangles += len(part.data.loop_triangles)
        matrix = part.matrix_basis
        radius = max(radius, max((matrix @ v.co).length for v in part.data.vertices))
    scene, camera = _setup(radius)
    sky = _sky()
    rows = len(_VIEWS) // _COLUMNS
    sheet = np.ones((rows * _TILE, _COLUMNS * _TILE, 4), dtype=np.float32)
    timings = []
    scratch = out / f'.turntable-{uuid4().hex}.png'
    scene.render.filepath = str(scratch)
    try:
        for index, (azimuth, elevation, blur) in enumerate(_VIEWS):
            _position(camera, radius, azimuth, elevation)
            set_prop_blur(drone, blur)
            start = perf_counter()
            bpy.ops.render.render(write_still=True)
            timings.append((perf_counter() - start) * 1000)
            row, column = divmod(index, _COLUMNS)
            y, x = (rows - 1 - row) * _TILE, column * _TILE
            sheet[y:y + _TILE, x:x + _TILE, :3] = _over_sky(scratch, sky)
    finally:
        scratch.unlink(missing_ok=True)
    path = out / f'turntable_{kind}.jpg'
    image = bpy.data.images.new(kind, width=sheet.shape[1], height=sheet.shape[0], alpha=False)
    image.pixels.foreach_set(sheet.ravel())
    image.file_format = 'JPEG'
    image.save(filepath=str(path), quality=95)
    print(f'{kind}: {triangles} triangles including rotor alternatives, '
          f'{median(timings):.0f} ms/view median, {sum(timings):.0f} ms total -> {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = parser.parse_args(argv).out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for kind, seed in (('mavic', 1), ('fpv', 2), ('hex', 1)):
        _render_sheet(kind, seed, out)
    print(f'EEVEE device: {gpu.platform.renderer_get()}', flush=True)


if __name__ == '__main__':
    main()
