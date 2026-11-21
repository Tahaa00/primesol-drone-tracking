"""Build and pack the fixed village and export its shot-planning metadata."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drone_model import _material
from scene_setup import add_leaf_cluster, build_tree, obj_from_bm, setup_ground, setup_world


def mesh(name, vertices, faces, material):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box(name, position, size, material):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Diagonal((*size, 1)))
    obj = obj_from_bm(name, bm, [material])
    obj.location = position
    return obj


def house(width, wall_color):
    w, d, h = width / 2, width * .37, 3.9
    walls = _material("Painted plaster", wall_color, .85)
    roof = _material("Roof tile", (.22, .075, .042), .85)
    door = _material("Painted timber", (.055, .12, .13), .73)
    glass = _material("Blue glazing", (.10, .24, .32), .34)
    trim = _material("Ivory trim", (.73, .67, .51), .81)
    parts = [box("Walls", (0, 0, h / 2), (2 * w, 2 * d, h), walls)]
    a, b = w + .20, d + .24
    parts.append(mesh("Gabled roof", [
        (-a, -b, h), (a, -b, h), (0, -b, h + 1.7),
        (-a, b, h), (a, b, h), (0, b, h + 1.7),
    ], [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], roof))
    parts.append(box("Door", (0, -d - .035, 1.07), (1.07, .10, 2.14), door))
    for x in (-w * .54, w * .54):
        parts.append(box("Window frame", (x, -d - .03, 2.25), (1.14, .11, 1.27), trim))
        parts.append(box("Window", (x, -d - .10, 2.25), (.94, .06, 1.04), glass))
        parts.append(box("Sill", (x, -d - .12, 1.69), (1.23, .18, .09), trim))
    return parts


def alpha_cutout(material):
    if not material or not material.use_nodes:
        return
    material.surface_render_method = 'DITHERED'
    nodes, links = material.node_tree.nodes, material.node_tree.links
    for shader in list(nodes):
        if shader.type != 'BSDF_PRINCIPLED':
            continue
        alpha = shader.inputs["Alpha"]
        source = alpha.links[0].from_socket if alpha.is_linked else None
        threshold = .5
        # Some local packs substitute RGB JPEGs for opacity-bearing diffuse
        # images. These three atlases encode the leaf silhouette against black.
        black_atlas = ("island_tree_02_leaves", "tree_small_02_leaves", "fir_sapling_medium_twigs")
        diffuse = next((node for node in nodes if node.type == 'TEX_IMAGE' and node.image
                        and any(atlas in node.image.name for atlas in black_atlas)
                        and "_diff_" in node.image.name and node.image.depth in (24, 96)), None)
        if diffuse:
            source = diffuse.outputs["Color"]
            threshold = .009
        if source is not None:
            cut = nodes.new('ShaderNodeMath')
            cut.operation = 'GREATER_THAN'
            cut.inputs[1].default_value = threshold
            links.new(source, cut.inputs[0])
            links.new(cut.outputs[0], alpha)


def import_meshes(path, vegetation=False):
    if not path or not path.is_file():
        return []
    existing = set(bpy.data.objects)
    try:
        if path.suffix.lower() == ".fbx":
            if hasattr(bpy.ops.wm.fbx_import, "get_rna_type"):
                try:
                    bpy.ops.wm.fbx_import.get_rna_type()
                except KeyError:
                    bpy.ops.import_scene.fbx(filepath=str(path))
                else:
                    bpy.ops.wm.fbx_import(filepath=str(path))
            else:
                bpy.ops.import_scene.fbx(filepath=str(path))
        else:
            bpy.ops.import_scene.gltf(filepath=str(path))
        bpy.context.view_layer.update()
        created = sorted(set(bpy.data.objects) - existing, key=lambda obj: obj.name)
        parts = [obj for obj in created if obj.type == 'MESH']
        if "pine_sapling_small" in path.stem:
            variant = [obj for obj in parts if obj.name.startswith("pine_sapling_small_a")]
            parts = variant or parts
        for obj in parts:
            matrix = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = matrix
            if vegetation:
                for material in obj.data.materials:
                    if material and not material.get("synth_cutout"):
                        alpha_cutout(material)
                        material["synth_cutout"] = True
        for obj in created:
            if obj not in parts:
                bpy.data.objects.remove(obj, do_unlink=True)
        if parts:
            return parts
    except (RuntimeError, ValueError, OSError) as exc:
        for obj in set(bpy.data.objects) - existing:
            bpy.data.objects.remove(obj, do_unlink=True)
        print(f"{path.name}: {exc}; using procedural geometry", flush=True)
    return []


def bounds(parts):
    points = [obj.matrix_world @ Vector(corner) for obj in parts for corner in obj.bound_box]
    return (Vector(min(point[i] for point in points) for i in range(3)),
            Vector(max(point[i] for point in points) for i in range(3)))


def place_group(name, parts, x, y, *, width=None, height=None, source=None):
    bpy.context.view_layer.update()
    lo, hi = bounds(parts)
    size = hi - lo
    scale = width / max(size.x, size.y) if width else height / size.z if height else 1
    origin = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    placement = Matrix.Translation((x, y, 0)) @ Matrix.Scale(scale, 4) @ Matrix.Translation(-origin)
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    root.location = (x, y, 0)
    for obj in parts:
        world = placement @ obj.matrix_world
        obj.parent = root
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_local = Matrix.Translation((-x, -y, 0)) @ world
        obj["synth_occluder"] = name
    bpy.context.view_layer.update()
    lo, hi = bounds(parts)
    return {"position": list((lo + hi) / 2), "size": list(hi - lo), "source": source or "procedural"}


def ground(assets):
    setup_ground(160)
    obj = bpy.data.objects["Ground"]
    obj["synth_occluder"] = obj.name
    if not assets:
        return
    directory = assets / "ph_texture_grass_path_2"
    mat = obj.data.materials[0]
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    coord = nodes.get("Texture Coordinate")
    vector = nodes.new("ShaderNodeVectorMath")
    vector.operation = 'SCALE'
    vector.inputs["Scale"].default_value = .35
    links.new(coord.outputs["Object"], vector.inputs[0])
    for suffix, socket in (("diff", "Base Color"), ("rough", "Roughness"), ("nor_gl", "Normal")):
        path = directory / f"grass_path_2_{suffix}_1k.jpg"
        if not path.is_file():
            continue
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = bpy.data.images.load(str(path))
        links.new(vector.outputs["Vector"], texture.inputs["Vector"])
        output = texture.outputs["Color"]
        if suffix != "diff":
            texture.image.colorspace_settings.name = "Non-Color"
        if suffix == "nor_gl":
            normal = nodes.new("ShaderNodeNormalMap")
            links.new(output, normal.inputs["Color"])
            output = normal.outputs["Normal"]
        links.new(output, shader.inputs[socket])


def sky(scene, assets):
    if assets and (assets / "ph_hdri_noon_grass/noon_grass_2k.exr").is_file():
        setup_world(scene, {"hdri": "noon_grass", "strength": .8, "rotation": 0}, assets)
        return
    scene.world = bpy.data.worlds.new("Daylight sky")
    scene.world.use_nodes = True
    nodes = scene.world.node_tree.nodes
    sky_texture = nodes.new("ShaderNodeTexSky")
    sky_texture.sky_type = 'HOSEK_WILKIE'
    sky_texture.sun_direction = (.35, -.50, .79)
    scene.world.node_tree.links.new(sky_texture.outputs["Color"], nodes["Background"].inputs["Color"])
    light = bpy.data.lights.new("Daylight", 'SUN')
    light.energy = 2
    light.angle = math.radians(8)
    obj = bpy.data.objects.new(light.name, light)
    scene.collection.objects.link(obj)
    obj.rotation_euler = (.45, -.35, -.25)


def camera(scene, name, x, y, aim):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = 'HORIZONTAL'
    data.sensor_width = 36
    data.lens = data.sensor_width / (2 * math.tan(math.radians(30)))
    data.clip_end = 400
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = (x, y, 1.6)
    obj.rotation_euler = (Vector(aim) - obj.location).to_track_quat('-Z', 'Y').to_euler()
    rotation = obj.rotation_euler.to_matrix()
    return obj, {"position": list(obj.location), "hfov_deg": 60,
                 "right": list(rotation.col[0]), "up": list(rotation.col[1]),
                 "forward": list(-rotation.col[2])}


def build(out, assets):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    sky(scene, assets)
    ground(assets)
    rng = random.Random(34)
    objects = {}
    buildings = (assets / "quaternius_ultimate_textured_buildings"
                 / "Ultimate Textured Building Pack - Dec 2019"
                 / "Models with Materials/FBX") if assets else None
    # Use house variants with solid front walls for a repeatable house occlusion.
    fbx = [buildings / f"{stem}_Mat.fbx" for stem in
           ("1Story_GableRoof", "2Story_GableRoof", "1Story_RoundRoof")] if buildings else []
    for i, (x, y, width, color) in enumerate([
        (-11, 25, 7, (.56, .30, .18)), (0, 21, 8, (.64, .56, .38)),
        (13, 27, 8, (.37, .44, .47)),
    ], 1):
        path = fbx[i - 1] if len(fbx) >= i else None
        parts = import_meshes(path)
        source = path.stem if parts else None
        size = None
        if parts:
            lo, hi = bounds(parts)
            size = hi - lo
        if size is not None and (min(size) < .001 or not .28 <= size.z / max(size.x, size.y) <= 1.9):
            for obj in parts:
                bpy.data.objects.remove(obj, do_unlink=True)
            parts, source = [], None
        name = f"house_{i}"
        objects[name] = place_group(name, parts or house(width, color), x, y, width=width, source=source)
        # Aim below the roof, through the wall's main storey.
        p = objects[name]["position"]
        objects[name]["aim"] = [p[0], p[1], min(2.1, p[2])]

    bark = _material("Bark", (.075, .043, .027), .91)
    leaves = _material("Leaves", (.063, .16, .034), .82)
    trees = [
        ("island_tree_02", 4.0, 11, 5.2),
        ("pine_sapling_small", -5, 11.5, 3),
        (None, 12, 18, 6.3),
        ("tree_small_02", -16, 28, 6.1),
        ("fir_sapling_medium", 18, 30, 5),
    ]
    for i, (asset, x, y, height) in enumerate(trees, 1):
        name = f"tree_{i}"
        path = assets / f"ph_tree_{asset}/{asset}_1k.gltf" if assets and asset else None
        parts = import_meshes(path, vegetation=True)
        source = asset if parts else None
        if not parts:
            parts = build_tree(rng, name, (0, 0, 0), height * .72, .8, bark, leaves)
        objects[name] = place_group(name, parts, x, y, height=height, source=source)
        objects[name]["aim"] = [x, y, height * .71]

    for i, (asset, x, y) in enumerate((("01", -3, 9), ("02", 3.4, 13), ("04", 10, 19)), 1):
        name = f"bush_{i}"
        path = assets / f"ph_shrub_shrub_{asset}/shrub_{asset}_1k.gltf" if assets else None
        parts = import_meshes(path, vegetation=True)
        source = path.stem if parts else None
        if not parts:
            bm = bmesh.new()
            add_leaf_cluster(rng, bm, Vector((0, 0, .5)), .65, 240, .075, .12)
            parts = [obj_from_bm(name, bm, [leaves])]
        objects[name] = place_group(name, parts, x, y, height=1.1, source=source)

    cameras = {}
    for name, x, y, aim in (("cam_street", 0, 0, (0, 20, 4.4)),
                            ("cam_garden", 8, 3, (3, 21, 4.2))):
        obj, cameras[name] = camera(scene, name, x, y, aim)
        if scene.camera is None:
            scene.camera = obj
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 16
    scene.eevee.use_raytracing = False
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8
    bpy.context.preferences.filepaths.save_version = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    out.with_suffix(".objects.json").write_text(json.dumps(
        {"objects": objects, "cameras": cameras}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=os.environ.get("SYNTH3D_ASSETS"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.assets_root and not args.assets_root.is_dir():
        parser.error(f"Asset directory does not exist: {args.assets_root}")
    build(args.out.resolve(), args.assets_root.resolve() if args.assets_root else None)
