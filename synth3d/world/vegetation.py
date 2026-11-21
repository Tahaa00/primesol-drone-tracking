"""Instanced village foliage and camera-local lawn grass."""

import math
import random

import bmesh
import bpy
from mathutils import Matrix

import common
import layout


PREVIEW_CAMERAS = [
    dict(name="grove", x=-15, y=-45, yaw=30, pitch=40),
    dict(name="street", x=-60, y=-4, yaw=60, pitch=12),
    dict(name="field_edge", x=-90, y=-70, yaw=70, pitch=6),
]

COLLECTION = "Vegetation"
TREE_FILES = {
    "island_tree_02": {"linden": "island_tree_02_LOD0"},
    "tree_small_02": {"birch": "tree_small_02_LOD0"},
    "fir_sapling_medium": {
        f"fir_{variant}": f"fir_sapling_medium_{variant}_LOD0" for variant in "abc"
    },
    "pine_sapling_small": {"pine": "pine_sapling_small_a"},
}
SHRUB_FILES = {
    "shrub_02": [f"shrub_02_{variant}" for variant in "abcd"],
    "shrub_04": ["shrub_04"],
}


def _import(asset, family, names):
    source = f"ph_{family}_{asset}/{asset}_1k.gltf"
    imported = common.import_gltf(common.ASSETS / source)
    common.to_templates(imported)
    templates = {obj.name: obj for obj in imported if obj.name in names}
    for obj in imported:
        if obj.name not in templates:
            bpy.data.objects.remove(obj, do_unlink=True)
    return source, templates


def _is_foliage(material):
    return material.name.split(".")[0].endswith(("_leaves", "_twigs", "_twig"))


def _foliage_material(material):
    material.surface_render_method = "DITHERED"
    material.use_backface_culling = False
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    pending = list(shader.inputs["Alpha"].links)
    visited = set()
    while pending:
        link = pending.pop()
        node = link.from_node
        if node.type == "TEX_IMAGE" and node.image and link.from_socket.name == "Alpha":
            return
        if node not in visited:
            visited.add(node)
            pending.extend(edge for socket in node.inputs for edge in socket.links)
    raise ValueError(f"{material.name} has no image alpha feeding Principled Alpha")


def _triangles(mesh):
    return sum(face.loop_total - 2 for face in mesh.polygons)


def _recenter(obj, trunk_slots=None):
    mesh = obj.data
    mesh.transform(obj.matrix_world)
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    z_min = min(vertex.co.z for vertex in mesh.vertices)
    z_max = max(vertex.co.z for vertex in mesh.vertices)
    near_ground = {
        vertex.index for vertex in mesh.vertices
        if vertex.co.z <= z_min + (z_max - z_min) * 0.025
    }
    base = near_ground
    if trunk_slots is not None:
        base = {
            index for face in mesh.polygons if face.material_index in trunk_slots
            for index in face.vertices if index in near_ground
        } or near_ground
    coords = [mesh.vertices[index].co for index in base]
    x, y = [(min(v[axis] for v in coords) + max(v[axis] for v in coords)) / 2 for axis in (0, 1)]
    mesh.transform(Matrix.Translation((-x, -y, -z_min)))
    return z_max - z_min


def _thin_cards(bm, fraction, seed):
    """Drop connected leaf islands while preserving the UVs of surviving cards."""
    randomizer = random.Random(seed)
    removed = []
    for vertex in bm.verts:
        if vertex.tag:
            continue
        vertex.tag = True
        island = [vertex]
        for current in island:
            for edge in current.link_edges:
                neighbor = edge.other_vert(current)
                if not neighbor.tag:
                    neighbor.tag = True
                    island.append(neighbor)
        if randomizer.random() < fraction:
            removed.extend(island)
    bmesh.ops.delete(bm, geom=removed, context="VERTS")


def _split(obj, name, foliage_slots, crown, thinning):
    mesh = obj.data.copy()
    mesh.name = name
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        other_faces = [face for face in bm.faces if (face.material_index in foliage_slots) != crown]
        bmesh.ops.delete(bm, geom=other_faces, context="FACES")
        if thinning:
            _thin_cards(bm, thinning, f"{layout.SEED}:{name}")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    template = bpy.data.objects.new(name, mesh)
    common.templates_collection().objects.link(template)
    return template


def _decimate(template):
    scene_objects = bpy.context.scene.collection.objects
    scene_objects.link(template)
    modifier = template.modifiers.new("Reduce branch geometry", "DECIMATE")
    modifier.ratio = 0.4
    depsgraph = bpy.context.evaluated_depsgraph_get()
    reduced = bpy.data.meshes.new_from_object(template.evaluated_get(depsgraph))
    template.modifiers.remove(modifier)
    original = template.data
    template.data = reduced
    bpy.data.meshes.remove(original)
    scene_objects.unlink(template)


def _tree_templates():
    templates = {}
    for asset, variants in TREE_FILES.items():
        source, imported = _import(asset, "tree", variants.values())
        for species, asset_name in variants.items():
            obj = imported[asset_name]
            common.make_dithered(obj)
            foliage = set()
            for index, material in enumerate(obj.data.materials):
                if _is_foliage(material):
                    _foliage_material(material)
                    foliage.add(index)
            bark = set(range(len(obj.data.materials))) - foliage
            height = _recenter(obj, bark)
            before_trunk = before_crown = 0
            for face in obj.data.polygons:
                if face.material_index in foliage:
                    before_crown += face.loop_total - 2
                else:
                    before_trunk += face.loop_total - 2
            # Birch is much heavier than the other assets. Allow a lighter crown
            # for the street and field, keeping the full density variant in the grove.
            thinning = 0.4 if before_crown > 600_000 else 0.0
            trunk = _split(obj, f"_{species}_trunk", foliage, False, 0)
            if before_trunk > 300_000:
                _decimate(trunk)
            crown = _split(obj, f"_{species}_crown", foliage, True, thinning)
            distant = (
                _split(obj, f"_{species}_crown_distant", foliage, True, 0.55)
                if species == "birch" else crown
            )
            original = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(original)
            print(f"VEGETATION {species}: trunk {before_trunk}->{_triangles(trunk.data)}, "
                  f"crown {before_crown}->{_triangles(crown.data)}"
                  + (f", distant crown {_triangles(distant.data)}" if distant != crown else ""),
                  flush=True)
            templates[species] = trunk, crown, distant, height, source
    return templates


def _trees(reg):
    templates = _tree_templates()
    for tree in layout.TREES:
        name, species = tree["name"], tree["species"]
        trunk, crown, distant, height, source = templates[species]
        if species == "birch":
            distance = min(math.hypot(tree["x"] - cam["x"], tree["y"] - cam["y"])
                           for cam in layout.CAMERAS)
            if distance >= 13:
                crown = distant
        randomizer = random.Random(f"{layout.SEED}:{name}")
        yaw = randomizer.uniform(0, 360)
        tilt = math.radians(randomizer.uniform(-2, 2))
        for template, suffix, occlusion in (
            (trunk, "trunk", "opaque"), (crown, "crown", "see_through")
        ):
            obj = common.linked_copy(template, f"{name}_{suffix}",
                                     (tree["x"], tree["y"], 0), yaw, tree["height"] / height)
            obj.matrix_world = obj.matrix_world @ Matrix.Rotation(tilt, 4, "X")
            reg.add(obj, f"tree_{suffix}", occlusion, source=source,
                    collection=COLLECTION, species=species)


def _bushes(reg):
    variants = []
    for asset, names in SHRUB_FILES.items():
        source, imported = _import(asset, "shrub", names)
        for name in names:
            obj = imported[name]
            _recenter(obj)
            common.make_dithered(obj)
            for material in obj.data.materials:
                _foliage_material(material)
            print(f"VEGETATION {name}: {_triangles(obj.data)} triangles unchanged", flush=True)
            scale_range = (2.5, 3.5) if asset == "shrub_04" else (0.9, 1.4)
            variants.append((obj, source, scale_range))
    for index, (x, y) in enumerate(layout.BUSHES, 1):
        name = f"bush_{index:02d}"
        randomizer = random.Random(f"{layout.SEED}:{name}")
        template, source, scale_range = randomizer.choice(variants)
        obj = common.linked_copy(template, name, (x, y, 0), randomizer.uniform(0, 360),
                                 randomizer.uniform(*scale_range))
        reg.add(obj, "bush", "see_through", source=source, collection=COLLECTION)


def _grass_mesh():
    verts, faces, densities, centers = [], [], [], []
    sides = 64
    for cam in layout.CAMERAS:
        x, y = cam["x"], cam["y"]
        center = len(verts)
        verts.append((x, y, 0.006))
        for radius in (8, layout.GRASS_PATCH_RADIUS):
            for step in range(sides):
                angle = math.tau * step / sides
                verts.append((x + radius * math.cos(angle), y + radius * math.sin(angle), 0.006))
        for step in range(sides):
            inner = center + 1 + step
            next_inner = center + 1 + (step + 1) % sides
            faces.extend(((center, inner, next_inner),
                          (inner, inner + sides, next_inner + sides, next_inner)))
            densities.extend((150.0, 25.0))
            centers.extend(((x, y, 0.006),) * 2)
    # Loose vertices provide the nearest-camera field for overlapping patches.
    verts.extend((cam["x"], cam["y"], 0.006) for cam in layout.CAMERAS)
    for blade in range(6):
        randomizer = random.Random(layout.SEED + blade)
        angle = blade * math.tau / 6 + randomizer.uniform(-0.25, 0.25)
        dx, dy = math.cos(angle), math.sin(angle)
        radius = randomizer.uniform(0.008, 0.025)
        x, y = radius * dx, radius * dy
        width = randomizer.uniform(0.003, 0.007)
        height = randomizer.uniform(0.06, 0.14)
        lean = randomizer.uniform(0.018, 0.062)
        first = len(verts)
        verts.extend((
            (x - dy * width, y + dx * width, 0),
            (x + dy * width, y - dx * width, 0),
            (x + dx * lean * 0.24 - dy * width * 0.7,
             y + dy * lean * 0.24 + dx * width * 0.7, height * 0.59),
            (x + dx * lean, y + dy * lean, height),
        ))
        faces.extend(((first, first + 1, first + 2), (first + 1, first + 3, first + 2)))
        densities.extend((0.0, 0.0))
        centers.extend(((0.0, 0.0, 0.0),) * 2)
    mesh = bpy.data.meshes.new("grass_discs_and_blades")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    density = mesh.attributes.new("grass_density", "FLOAT", "FACE")
    density.data.foreach_set("value", densities)
    center = mesh.attributes.new("grass_camera", "FLOAT_VECTOR", "FACE")
    center.data.foreach_set("vector", [axis for point in centers for axis in point])
    for name, color in (
        ("grass_green", (0.135, 0.23, 0.044)),
        ("grass_yellow_green", (0.25, 0.31, 0.073)),
    ):
        mesh.materials.append(common.simple_material(name, color, roughness=0.85))
    for blade_face in mesh.polygons[-12:]:
        blade_face.material_index = int(blade_face.index % 6 < 2)
    return mesh


def _grass_nodes():
    group = bpy.data.node_groups.new("Camera lawn grass", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")

    def connect(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            group.links.new(value, socket)
        else:
            socket.default_value = value

    def node(kind, label="", **inputs):
        result = group.nodes.new(kind)
        result.label = label
        for name, value in inputs.items():
            connect(value, result.inputs[name])
        return result

    def math_node(operation, left, right, label=""):
        result = node("ShaderNodeMath", label)
        result.operation = operation
        connect(left, result.inputs[0])
        connect(right, result.inputs[1])
        return result.outputs[0]

    def attribute(name, data_type):
        result = node("GeometryNodeInputNamedAttribute", name, Name=name)
        result.data_type = data_type
        return result.outputs["Attribute"]

    geometry = node("NodeGroupInput").outputs["Geometry"]
    density = attribute("grass_density", "FLOAT")
    center = attribute("grass_camera", "FLOAT_VECTOR")
    split = node("GeometryNodeSeparateGeometry", "Separate lawn from blade mesh",
                 Geometry=geometry, Selection=math_node("GREATER_THAN", density, 0))
    split.domain = "FACE"
    # Face separation leaves loose vertices in the inverted output. Remove them
    # before using that output as the blade instance.
    neighbors = node("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"]
    loose = node("GeometryNodeSeparateGeometry", "Extract camera centers",
                 Geometry=geometry, Selection=math_node("LESS_THAN", neighbors, 1))
    blade = node("GeometryNodeSeparateGeometry", "Keep connected blade vertices",
                 Geometry=split.outputs["Inverted"],
                 Selection=math_node("GREATER_THAN", neighbors, 0)).outputs["Selection"]
    position = node("GeometryNodeInputPosition").outputs["Position"]
    proximity = node("GeometryNodeProximity", "Distance to nearest camera")
    proximity.target_element = "POINTS"
    connect(loose.outputs["Selection"], proximity.inputs["Geometry"])
    connect(position, proximity.inputs["Sample Position"])
    distance = node("ShaderNodeVectorMath", "Distance to source camera")
    distance.operation = "DISTANCE"
    connect(position, distance.inputs[0])
    connect(center, distance.inputs[1])
    discard = math_node("GREATER_THAN", distance.outputs["Value"],
                        math_node("ADD", proximity.outputs["Distance"], 0.001))
    xy = node("ShaderNodeSeparateXYZ", Vector=position).outputs
    for name, (x0, y0, x1, y1) in (layout.ROADS | layout.SIDEWALKS).items():
        inside_x = math_node("MULTIPLY", math_node("GREATER_THAN", xy["X"], x0),
                             math_node("LESS_THAN", xy["X"], x1))
        inside_y = math_node("MULTIPLY", math_node("GREATER_THAN", xy["Y"], y0),
                             math_node("LESS_THAN", xy["Y"], y1))
        discard = math_node("MAXIMUM", discard, math_node("MULTIPLY", inside_x, inside_y, name))

    points = node("GeometryNodeDistributePointsOnFaces", "Dense inner and sparse outer rings",
                  Mesh=split.outputs["Selection"], Density=density, Seed=layout.SEED)
    points = node("GeometryNodeDeleteGeometry", "Keep nearest patch and clear hardscape",
                  Geometry=points.outputs["Points"], Selection=discard).outputs["Geometry"]

    def random_float(lower, upper, seed):
        result = node("FunctionNodeRandomValue")
        result.data_type = "FLOAT"
        result.inputs["Min"].default_value = lower
        result.inputs["Max"].default_value = upper
        result.inputs["Seed"].default_value = seed
        return result.outputs["Value"]

    yaw = node("ShaderNodeCombineXYZ", Z=random_float(0, math.tau, layout.SEED + 1))
    instances = node("GeometryNodeInstanceOnPoints", Points=points, Instance=blade,
                     Rotation=yaw.outputs["Vector"], Scale=random_float(0.72, 1.22, layout.SEED))
    node("NodeGroupOutput", Geometry=instances.outputs["Instances"])
    return group


def build(reg):
    _trees(reg)
    _bushes(reg)
    grass = bpy.data.objects.new("grass_patches", _grass_mesh())
    grass.modifiers.new("Lawn grass instances", "NODES").node_group = _grass_nodes()
    reg.add(grass, "grass", "ground", source="procedural", collection=COLLECTION)
