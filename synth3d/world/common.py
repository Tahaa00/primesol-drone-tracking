"""Shared helpers for the village world parts (Blender 5.2, headless).

Every part module exposes ``build(reg: Registry) -> None`` and registers each
object it creates with ``reg.add(...)``. The registry assigns ``pass_index``
(= manifest id), collections and the manifest record. No absolute paths here:
assets are found through ``asset_root()``.
"""

import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

WORLD_DIR = Path(__file__).resolve().parent
if str(WORLD_DIR) not in sys.path:
    sys.path.insert(0, str(WORLD_DIR))
import layout  # noqa: E402

OCCLUSION = ("opaque", "see_through", "ground")


# ---------------------------------------------------------------- CLI / assets
def script_args(argv=None):
    argv = sys.argv if argv is None else argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def asset_root(explicit=None):
    """--assets value, else $PRIMESOL_ASSETS, else walk up for datasets/external/sources.csv."""
    for cand in (explicit, os.environ.get("PRIMESOL_ASSETS")):
        if cand:
            return Path(cand).resolve()
    for parent in [WORLD_DIR, *WORLD_DIR.parents]:
        probe = parent / "datasets" / "external"
        if (probe / "sources.csv").is_file():
            return probe
    raise FileNotFoundError("asset root not found: pass --assets or set PRIMESOL_ASSETS")


ASSETS = None  # set by set_assets()


def set_assets(path):
    global ASSETS
    ASSETS = Path(path)
    return ASSETS


# ---------------------------------------------------------------- registry
class Registry:
    def __init__(self, scene=None):
        self.scene = scene or bpy.context.scene
        self.records = {}
        self._next_id = 1

    def collection(self, name):
        coll = bpy.data.collections.get(name)
        if coll is None:
            coll = bpy.data.collections.new(name)
            self.scene.collection.children.link(coll)
        return coll

    def add(self, obj, type, occlusion, source="procedural", collection="Misc", **extra):
        """Link obj into `collection`, give it a unique pass_index and remember its record."""
        assert occlusion in OCCLUSION, occlusion
        assert obj.name not in self.records, f"duplicate name {obj.name}"
        coll = self.collection(collection)
        for c in list(obj.users_collection):
            if c is not coll:
                c.objects.unlink(obj)
        if obj.name not in coll.objects:
            coll.objects.link(obj)
        obj.pass_index = self._next_id
        self.records[obj.name] = dict(id=self._next_id, type=type, occlusion=occlusion,
                                      source=source, collection=collection, **extra)
        self._next_id += 1
        return obj

    def manifest_objects(self):
        """World-space AABB + triangle count from the evaluated objects."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        out = {}
        for name, rec in self.records.items():
            obj = bpy.data.objects[name]
            ev = obj.evaluated_get(depsgraph)
            pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
            lo = [min(p[i] for p in pts) for i in range(3)]
            hi = [max(p[i] for p in pts) for i in range(3)]
            tris = 0
            if obj.type == 'MESH':
                mesh = ev.to_mesh()
                mesh.calc_loop_triangles()
                tris = len(mesh.loop_triangles)
                ev.to_mesh_clear()
            out[name] = dict(rec, position=[round(v, 3) for v in obj.matrix_world.translation],
                             size=[round(h - l, 3) for l, h in zip(lo, hi)],
                             bbox_min=[round(v, 3) for v in lo], bbox_max=[round(v, 3) for v in hi],
                             triangles=tris)
        return out


# ---------------------------------------------------------------- materials
_MAT_CACHE = {}

# key -> (ambientCG id, texture size in m, tint RGB or None)
PBR = {
    "brick": ("Bricks075A", 1.6, None),
    "plaster_white": ("PaintedPlaster017", 2.0, (0.93, 0.92, 0.88)),
    "plaster_grey": ("PaintedPlaster017", 2.0, (0.74, 0.75, 0.75)),
    "plaster_ochre": ("Plaster003", 2.0, (0.92, 0.80, 0.55)),
    "plaster_salmon": ("Plaster003", 2.0, (0.93, 0.72, 0.62)),
    "roof_tiles_red": ("RoofingTiles006", 2.4, None),
    "roof_tiles_dark": ("RoofingTiles013A", 2.4, None),
    "asphalt": ("Asphalt025C", 4.0, None),
    "paving": ("PavingStones070", 2.0, None),
    "wood_siding": ("WoodSiding008", 2.0, None),
    "concrete": ("Concrete034", 3.0, None),
    "grass": ("Grass004", 2.5, None),
    "grass_field": ("Grass004", 3.0, (0.95, 0.92, 0.70)),
    "gravel": ("Gravel022", 2.0, None),
}


def _tex(nodes, path, non_color):
    node = nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        node.image.colorspace_settings.name = "Non-Color"
    node.projection = 'BOX'
    node.projection_blend = 0.2
    return node


def pbr_material(key):
    """Box-projected (object coordinates) ambientCG material; cached by key."""
    if key in _MAT_CACHE:
        return _MAT_CACHE[key]
    acg_id, size_m, tint = PBR[key]
    folder = ASSETS / f"acg_tex_{acg_id}"
    mat = bpy.data.materials.new(f"M_{key}")
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / size_m,) * 3
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    col = _tex(nodes, folder / f"{acg_id}_1K-JPG_Color.jpg", False)
    links.new(mapping.outputs["Vector"], col.inputs["Vector"])
    color_out = col.outputs["Color"]
    if tint:
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*tint, 1)
        links.new(color_out, mix.inputs["A"])
        color_out = mix.outputs["Result"]
    links.new(color_out, bsdf.inputs["Base Color"])
    rough_path = folder / f"{acg_id}_1K-JPG_Roughness.jpg"
    if rough_path.is_file():
        r = _tex(nodes, rough_path, True)
        links.new(mapping.outputs["Vector"], r.inputs["Vector"])
        links.new(r.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.85
    nrm_path = folder / f"{acg_id}_1K-JPG_NormalGL.jpg"
    if nrm_path.is_file():
        n = _tex(nodes, nrm_path, True)
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.8
        links.new(mapping.outputs["Vector"], n.inputs["Vector"])
        links.new(n.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    _MAT_CACHE[key] = mat
    return mat


def simple_material(name, color, roughness=0.6, metallic=0.0, alpha=1.0, transmission=0.0):
    key = ("simple", name)
    if key in _MAT_CACHE:
        return _MAT_CACHE[key]
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color[:3], 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if transmission:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if alpha < 1:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.surface_render_method = 'DITHERED'
    _MAT_CACHE[key] = mat
    return mat


def make_dithered(obj):
    """BLENDED materials vanish from data passes; DITHERED keeps alpha cut-outs."""
    for slot in obj.material_slots:
        if slot.material and slot.material.surface_render_method == 'BLENDED':
            slot.material.surface_render_method = 'DITHERED'


# ---------------------------------------------------------------- geometry
def obj_from_bmesh(name, bm, materials):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m in materials:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_box(bm, center, size, mat_index=0, rot_z=0.0):
    """Append an axis box (optionally rotated about Z) to bm, return its faces."""
    m = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, 'Z') @ Matrix.Diagonal((*size, 1))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    faces = list({f for v in res["verts"] for f in v.link_faces})
    for f in faces:
        f.material_index = mat_index
    return faces


def import_gltf(path):
    """Import a glTF file; return the new objects (meshes keep world transforms)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    return sorted(set(bpy.data.objects) - before, key=lambda o: o.name)


def templates_collection():
    coll = bpy.data.collections.get("_templates")
    if coll is None:
        coll = bpy.data.collections.new("_templates")
        bpy.context.scene.collection.children.link(coll)
        coll.hide_render = True
        coll.hide_viewport = True
    return coll


def to_templates(objs):
    coll = templates_collection()
    for o in objs:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
    return objs


def linked_copy(template, name, location=(0, 0, 0), rot_z_deg=0.0, scale=1.0):
    """New object sharing template's mesh data (instancing without copying geometry)."""
    obj = template.copy()  # data is shared, not copied
    obj.name = name
    obj.parent = None
    obj.matrix_world = (Matrix.Translation(location) @ Matrix.Rotation(math.radians(rot_z_deg), 4, 'Z')
                        @ Matrix.Diagonal((scale, scale, scale, 1)))
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------- camera / render
def camera_rotation(yaw_deg, pitch_deg, roll_deg=0.0):
    """Blender euler for our yaw/pitch convention (camera looks along -Z local)."""
    return (math.radians(90 + pitch_deg), math.radians(roll_deg), math.radians(yaw_deg - 90))


def make_camera(name, x, y, yaw, pitch, z=None, roll=0.0):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = 'HORIZONTAL'
    data.angle = math.radians(layout.HFOV_DEG)
    data.clip_start = 0.05
    data.clip_end = 3000
    cam = bpy.data.objects.new(name, data)
    cam.location = (x, y, layout.EYE_HEIGHT if z is None else z)
    cam.rotation_euler = camera_rotation(yaw, pitch, roll)
    bpy.context.scene.collection.objects.link(cam)
    return cam


def setup_render(scene, res_scale=1.0, samples=16):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x, scene.render.resolution_y = layout.RESOLUTION
    scene.render.resolution_percentage = int(round(100 * res_scale))
    scene.eevee.taa_render_samples = samples
    scene.eevee.use_raytracing = False
    scene.eevee.use_shadows = True
    scene.render.use_motion_blur = False
    scene.view_settings.view_transform = 'AgX'
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 90


def basic_light(scene):
    """Placeholder noon light for part tests (environment.py replaces it in the real build)."""
    world = bpy.data.worlds.new("World_test")
    scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    env = nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(ASSETS / "ph_hdri_noon_grass" / "noon_grass_2k.exr"), check_existing=True)
    links.new(env.outputs["Color"], nodes["Background"].inputs["Color"])
    sun = bpy.data.lights.new("Sun_test", 'SUN')
    sun.energy = 4.0
    sun.angle = math.radians(1.0)
    obj = bpy.data.objects.new("Sun_test", sun)
    obj.rotation_euler = (math.radians(35), 0, math.radians(30))
    scene.collection.objects.link(obj)


def scene_triangles(scene=None):
    """Triangles drawn by renderable objects (instances counted each time)."""
    scene = scene or bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total = 0
    cache = {}
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type != 'MESH' or not ob.original.visible_get():
            continue
        key = ob.data.name if hasattr(ob, "data") and ob.data else ob.name
        if key not in cache:
            mesh = ob.to_mesh()
            mesh.calc_loop_triangles()
            cache[key] = len(mesh.loop_triangles)
            ob.to_mesh_clear()
        total += cache[key]
    return total, sum(cache.values())
