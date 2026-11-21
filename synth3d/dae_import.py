"""Import the rigid COLLADA geometry used by the x500 and Crazyflie assets.

Meshes use flat PBR materials supplied by the caller. Skinning, animations,
and texture/effect graphs are outside this importer's scope.
"""

from functools import lru_cache
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import bpy
from mathutils import Matrix, Vector


def _positions(mesh, source_id):
    source = mesh.find(f"source[@id='{source_id}']")
    accessor = source.find("technique_common/accessor")
    array_id = accessor.get("source").removeprefix("#")
    numbers = list(map(float, source.findtext(f"float_array[@id='{array_id}']").split()))
    stride, offset = int(accessor.get("stride", 1)), int(accessor.get("offset", 0))
    return [tuple(numbers[i:i + 3])
            for i in range(offset, offset + stride * int(accessor.get("count")), stride)]


def _mesh_data(mesh):
    vertex_sources = {
        vertices.get("id"): vertices.find("input[@semantic='POSITION']").get("source").removeprefix("#")
        for vertices in mesh.findall("vertices")
    }
    verts, faces, source_offsets = [], [], {}
    for primitive in mesh:
        if primitive.tag not in ("triangles", "polylist"):
            continue
        inputs = primitive.findall("input")
        stride = 1 + max(int(inp.get("offset", 0)) for inp in inputs)
        pos = primitive.find("input[@semantic='VERTEX']")
        offset = int(pos.get("offset", 0))
        source = vertex_sources[pos.get("source").removeprefix("#")]
        if source not in source_offsets:
            source_offsets[source] = len(verts)
            verts.extend(_positions(mesh, source))
        base = source_offsets[source]
        indices = [int(i) + base for p in primitive.findall("p") for i in p.text.split()[offset::stride]]
        sizes = ([3] * int(primitive.get("count")) if primitive.tag == "triangles"
                 else map(int, primitive.findtext("vcount").split()))
        start = 0
        for size in sizes:
            face = tuple(indices[start:start + size])
            if len(set(face)) >= 3:
                faces.append(face)
            start += size
        if start != len(indices):
            raise ValueError("COLLADA primitive count does not match its index array")
    return verts, faces


def _node_matrix(node):
    mat = Matrix.Identity(4)
    for entry in node:
        if entry.tag not in ("matrix", "translate", "rotate", "scale"):
            continue
        v = list(map(float, entry.text.split()))
        if entry.tag == "matrix":
            transform = Matrix([v[i:i + 4] for i in range(0, 16, 4)])
        elif entry.tag == "translate":
            transform = Matrix.Translation(v)
        elif entry.tag == "rotate":
            transform = Matrix.Rotation(math.radians(v[3]), 4, Vector(v[:3]))
        else:
            transform = Matrix.Diagonal((*v, 1))
        mat @= transform
    return mat


@lru_cache(maxsize=8)
def _read(path):
    doc = ET.parse(path).getroot()
    for el in doc.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    up = doc.findtext("asset/up_axis", "Y_UP").strip()
    if up == "Z_UP":
        axes = Matrix.Identity(4)
    elif up == "Y_UP":
        axes = Matrix.Rotation(math.pi / 2, 4, "X")
    else:
        raise ValueError(f"Unsupported COLLADA up axis {up!r} in {path}")
    unit = doc.find("asset/unit")
    to_metres = Matrix.Scale(float(unit.get("meter", 1)) if unit is not None else 1, 4)
    geometries = {}
    for geometry in doc.findall("library_geometries/geometry"):
        mesh = geometry.find("mesh")
        if mesh is not None:
            geometries[geometry.get("id")] = (geometry.get("name", geometry.get("id")), *_mesh_data(mesh))

    scenes = doc.findall("library_visual_scenes/visual_scene")
    active = doc.find("scene/instance_visual_scene")
    if active is not None:
        scene_id = active.get("url").removeprefix("#")
        scenes = [scene for scene in scenes if scene.get("id") == scene_id]
        if not scenes:
            raise ValueError(f"Missing COLLADA visual scene {scene_id!r} in {path}")

    def walk(node, parent):
        matrix = parent @ _node_matrix(node)
        for instance in node.findall("instance_geometry"):
            geometry_id = instance.get("url").removeprefix("#")
            name, verts, faces = geometries[geometry_id]
            if faces:
                yield node.get("name") or name, verts, faces, matrix
        for child in node.findall("node"):
            yield from walk(child, matrix)

    basis = to_metres @ axes
    if scenes:
        parts = tuple(part for scene in scenes[:1] for node in scene.findall("node") for part in walk(node, basis))
    else:
        parts = tuple((name, verts, faces, basis) for name, verts, faces in geometries.values() if faces)
    if not parts:
        raise ValueError(f"No COLLADA triangle or polygon meshes in {path}")
    return parts


def import_dae(path, parent, material, transform=None):
    """Link the file's rigid mesh instances to a Blender parent and return them."""
    result = []
    for name, vertices, faces, matrix in _read(Path(path).resolve()):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        mesh.validate()
        mesh.update()
        mesh.materials.append(material)
        obj = bpy.data.objects.new(name, mesh)
        parent.users_collection[0].objects.link(obj)
        obj.parent = parent
        obj.matrix_local = matrix if transform is None else transform @ matrix
        result.append(obj)
    return result
