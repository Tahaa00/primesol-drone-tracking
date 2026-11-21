"""Terrain, ground cover and low occluders for the forest layout."""

from collections import defaultdict
import math
import random

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import common
import forest_layout as F


COLLECTION = "Ground"
GRID_STEP = 1.25
TERRAIN_EDGE = 110
ROAD_HALF_WIDTH = F.TRACK_WIDTH / 2
TRACK_SEGMENTS = [
    (ax, ay, bx - ax, by - ay, math.hypot(bx - ax, by - ay))
    for (ax, ay), (bx, by) in zip(F.TRACK, F.TRACK[1:])
]
PREVIEW_CAMERAS = [
    *F.CAMERAS,
    dict(name="close_outcrop", x=-25, y=30, z=F.ground_z(-25, 30) + F.EYE_HEIGHT,
         yaw=180, pitch=-5),
    dict(name="close_track", x=30.2, y=-43, z=F.ground_z(30.2, -43) + F.EYE_HEIGHT,
         yaw=123, pitch=-9),
]


def _track_offset(x, y):
    """Signed distance to the nearest segment, so the centre interpolates cleanly."""
    best = math.inf
    result = 0.0
    for ax, ay, dx, dy, length in TRACK_SEGMENTS:
        px, py = x - ax, y - ay
        t = min(1, max(0, (px * dx + py * dy) / length**2))
        distance = (px - t * dx)**2 + (py - t * dy)**2
        if distance < best:
            best = distance
            result = math.copysign(math.sqrt(distance), dx * py - dy * px)
    return result


def _mesh(name, vertices, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def _uv_layer(mesh, coords, name="UVMap"):
    mesh.uv_layers.new(name=name).data.foreach_set(
        "uv", [component for uv in coords for component in uv]
    )


def _attribute(mesh, name, kind, field, values):
    mesh.attributes.new(name, kind, "POINT").data.foreach_set(field, values)


def _input(tree, socket, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, socket)
    else:
        socket.default_value = value


def _math(tree, operation, a, b=0):
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    _input(tree, node.inputs[0], a)
    _input(tree, node.inputs[1], b)
    return node.outputs[0]


def _vector(tree, operation, a, b):
    node = tree.nodes.new("ShaderNodeVectorMath")
    node.operation = operation
    _input(tree, node.inputs[0], a)
    _input(tree, node.inputs["Scale" if operation == "SCALE" else 1], b)
    return node.outputs["Vector"]


def _ramp(tree, value, low, high, left=0, right=1):
    node = tree.nodes.new("ShaderNodeMapRange")
    node.interpolation_type = "SMOOTHERSTEP"
    for key, item in zip(("Value", "From Min", "From Max", "To Min", "To Max"),
                         (value, low, high, left, right)):
        _input(tree, node.inputs[key], item)
    return node.outputs["Result"]


def _noise(tree, coord, scale, detail=2):
    node = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(coord, node.inputs["Vector"])
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    return node.outputs


def _mix(tree, factor, a, b, mode="MIX"):
    node = tree.nodes.new("ShaderNodeMixRGB")
    node.blend_type = mode
    for socket, value in zip(node.inputs, (factor, a, b)):
        _input(tree, socket, value)
    return node.outputs["Color"]


def _map(tree, path, coords, non_color):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        node.image.colorspace_settings.name = "Non-Color"
    tree.links.new(coords, node.inputs["Vector"])
    return node.outputs["Color"]


def _polyhaven_maps(tree, name, coords, diffuse="diff"):
    folder = common.ASSETS / f"ph_texture_{name}"
    return tuple(_map(tree, folder / f"{name}_{suffix}_1k.jpg", coords, index > 0)
                 for index, suffix in enumerate((diffuse, "rough", "nor_gl")))


def _ambient_maps(tree, key, coords):
    asset, size, tint = common.PBR[key]
    coords = _vector(tree, "SCALE", coords, 1 / size)
    folder = common.ASSETS / f"acg_tex_{asset}"
    color, rough, normal = (
        _map(tree, folder / f"{asset}_1K-JPG_{suffix}.jpg", coords, i > 0)
        for i, suffix in enumerate(("Color", "Roughness", "NormalGL"))
    )
    if tint:
        color = _mix(tree, 1, color, (*tint, 1), "MULTIPLY")
    return color, rough, normal


def _blend_maps(tree, mask, a, b):
    return tuple(_mix(tree, mask, left, right) for left, right in zip(a, b))


def _surface_maps(tree, maps, normal_strength):
    bsdf = tree.nodes.get("Principled BSDF")
    color, rough, normal = maps
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = normal_strength
    _input(tree, normal_map.inputs["Color"], normal)
    for key, value in (
        ("Base Color", color), ("Roughness", rough), ("Normal", normal_map.outputs["Normal"])
    ):
        _input(tree, bsdf.inputs[key], value)


def _terrain_material():
    mat = bpy.data.materials.new("forest_floor_zones")
    tree = mat.node_tree
    coord = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]

    def zone(name):
        node = tree.nodes.new("ShaderNodeAttribute")
        node.attribute_name = name
        return node.outputs["Fac"]

    # Slightly distort the repeated UVs and use independent large-scale patches
    # for leaf litter, bare dirt and tint.
    warp = _noise(tree, coord, 0.22, 3)["Color"]
    coords = _vector(tree, "ADD", coord, _vector(tree, "SCALE", warp, 1.35))
    leaves = _polyhaven_maps(tree, "forest_leaves_02",
                             _vector(tree, "SCALE", coords, 1 / 3.7), "diffuse")
    floor = _polyhaven_maps(tree, "forest_floor", _vector(tree, "SCALE", coords, 1 / 4.2))
    mud = _polyhaven_maps(tree, "brown_mud_leaves_01",
                          _vector(tree, "SCALE", coords, 1 / 3.2))
    macro = _noise(tree, coord, 0.085, 3)["Fac"]
    litter = _blend_maps(tree, _ramp(tree, macro, 0.29, 0.71), leaves, floor)
    mud_patches = _ramp(tree, _noise(tree, coord, 0.18)["Fac"], 0.52, 0.75, 0, 0.85)
    litter = _blend_maps(tree, mud_patches, litter, mud)
    earth_tint = _mix(tree, macro, (0.36, 0.30, 0.23, 1), (0.65, 0.57, 0.46, 1))
    litter = (_mix(tree, 1, litter[0], earth_tint, "MULTIPLY"), *litter[1:])

    edge_noise = _noise(tree, coord, 0.48, 3)["Fac"]
    meadow = _ramp(tree, _math(tree, "ADD", zone("meadow_edge"),
                             _ramp(tree, edge_noise, 0.15, 0.85, -3, 3)), -3.4, 1.2, 1, 0)
    opening = _ramp(tree, _math(tree, "ADD", zone("clearing_edge"),
                              _ramp(tree, edge_noise, 0.15, 0.85, -2.8, 2.8)), -4.5, 1, 1, 0)
    grass = _ambient_maps(tree, "grass", coords)
    field = _ambient_maps(tree, "grass_field", coords)
    surface = _blend_maps(tree, opening, litter, grass)
    surface = _blend_maps(tree, meadow, surface, field)

    track = _math(tree, "ABSOLUTE", zone("track_offset"))
    shoulder = _math(tree, "ADD", track, _ramp(tree, edge_noise, 0.2, 0.8, -0.35, 0.35))
    outer = _ramp(tree, shoulder, ROAD_HALF_WIDTH - 0.23, ROAD_HALF_WIDTH + 0.37, 1, 0)
    # Off-centre grass also catches the edges of the two wheel ruts.
    centre = _math(tree, "ADD", track, _ramp(tree, edge_noise, 0.2, 0.8, -0.22, 0.16))
    wheel_ruts = _ramp(tree, centre, 0.16, 0.56)
    soil = _polyhaven_maps(tree, "dirt_floor", _vector(tree, "SCALE", coords, 1 / 3.5))
    gravel = _ambient_maps(tree, "gravel", coords)
    road = _blend_maps(tree, _ramp(tree, macro, 0.25, 0.75, 0.25, 0.68), soil, gravel)
    road = _blend_maps(tree, wheel_ruts, grass, road)
    color, rough, normal = _blend_maps(tree, outer, surface, road)
    shade = _ramp(tree, macro, 0.27, 0.73, 0.65, 0.95)
    color = _mix(tree, 1, color, shade, "MULTIPLY")
    _surface_maps(tree, (color, rough, normal), 0.65)
    return mat


def _terrain(reg):
    count = round(2 * TERRAIN_EDGE / GRID_STEP) + 1
    axis = [i * GRID_STEP - TERRAIN_EDGE for i in range(count)]
    vertices = [(x, y, F.ground_z(x, y)) for y in axis for x in axis]
    faces = [
        (i, i + 1, i + count + 1, i + count)
        for row in range(count - 1) for col in range(count - 1)
        for i in (row * count + col,)
    ]
    mesh = _mesh("terrain_forest", vertices, faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    _uv_layer(mesh, ((vertices[i][0] / 4, vertices[i][1] / 4) for face in faces for i in face))
    _attribute(mesh, "clearing_edge", "FLOAT", "value", [F.clearing_dist(x, y) for x, y, _ in vertices])
    _attribute(mesh, "meadow_edge", "FLOAT", "value", [y - F.edge_y(x) for x, y, _ in vertices])
    _attribute(mesh, "track_offset", "FLOAT", "value", [_track_offset(x, y) for x, y, _ in vertices])
    mesh.materials.append(_terrain_material())
    reg.add(bpy.data.objects.new("terrain_forest", mesh), "terrain", "ground",
            source="forest_layout.ground_z + Poly Haven / ambientCG 1K", collection=COLLECTION)


def _structure_clear(x, y, padding):
    for feature in (F.HUT, F.HUNTING_STAND):
        dx, dy = x - feature["x"], y - feature["y"]
        angle = math.radians(feature["yaw"])
        c, s = math.cos(angle), math.sin(angle)
        w, d = (feature["w"], feature["d"]) if "w" in feature else feature["cabin"][:2]
        if abs(c * dx + s * dy) < w / 2 + padding and abs(-s * dx + c * dy) < d / 2 + padding:
            return False
    return True


def _grass_points(rng):
    points, rotations, scales = [], [], []
    for iy in range(-108, 108):
        for ix in range(-108, 108):
            x, y = ix + 0.5, iy + 0.5
            meadow = y - F.edge_y(x)
            clearing = F.clearing_dist(x, y)
            track = F.track_dist(x, y)
            if meadow > 5 and clearing > 3 and track > 6:
                continue
            distance = min(math.hypot(x - cam["x"], y - cam["y"]) for cam in PREVIEW_CAMERAS)
            near = max(0, 1 - distance / 44)**2
            patch = 0.54 + 0.22 * math.sin(0.31 * x + math.cos(0.29 * y)) + 0.2 * math.cos(0.61 * y + x)
            density = (4 + 70 * near) * patch
            for _ in range(int(density + rng.random())):
                px, py = ix + rng.random(), iy + rng.random()
                td = F.track_dist(px, py)
                md = py - F.edge_y(px)
                cd = F.clearing_dist(px, py)
                margin = rng.uniform(-0.4, 0.5)
                centre = 0.21 + 0.095 * math.sin(0.77 * py) + margin * 0.18
                if centre < td < ROAD_HALF_WIDTH + margin * 0.9:
                    continue
                if md > margin * 6 and cd > margin * 4 and td > 2.65:
                    if rng.random() > max(0, 1 - (td - 2.65) / 2.8)**1.7:
                        continue
                if not _structure_clear(px, py, 0.35):
                    continue
                points.append((px, py, F.ground_z(px, py) - 0.027))
                rotations.extend((0, 0, rng.uniform(0, math.tau)))
                if td < 0.33:
                    height = rng.uniform(0.16, 0.24)
                elif md < -1:
                    height = rng.uniform(0.30, 0.70)
                else:
                    height = rng.uniform(0.15, 0.50)
                width = rng.uniform(0.65, 1.45)
                scales.extend((width, width, height))
    return points, rotations, scales


def _grass(reg, rng):
    points, rotation, scale = _grass_points(rng)
    blades, faces = [], []
    for i in range(8):
        angle = i * math.tau / 8 + rng.uniform(-0.38, 0.38)
        dx, dy = math.cos(angle), math.sin(angle)
        width = rng.uniform(0.003, 0.008)
        spread = rng.uniform(0.017, 0.105)
        bend = rng.uniform(0.05, 0.19)
        x, y = dx * spread, dy * spread
        height = 1 if i == 0 else rng.uniform(0.45, 0.95)
        k = len(points) + len(blades)
        mx, my = x + dx * bend * 0.24, y + dy * bend * 0.24
        half_mid = width * 0.66
        blades.extend(((x - dy * width, y + dx * width, 0), (x + dy * width, y - dx * width, 0),
                       (mx - dy * half_mid, my + dx * half_mid, height * 0.56),
                       (mx + dy * half_mid, my - dx * half_mid, height * 0.56),
                       (x + dx * bend, y + dy * bend, height)))
        faces.extend(((k, k + 1, k + 3, k + 2), (k + 2, k + 3, k + 4)))
    mesh = _mesh("grass_cover", points + blades, faces)
    _attribute(mesh, "grass_point", "BOOLEAN", "value", [True] * len(points) + [False] * len(blades))
    for name, values in (("grass_rotation", rotation), ("grass_scale", scale)):
        _attribute(mesh, name, "FLOAT_VECTOR", "vector", values + [0] * (3 * len(blades)))
    for i, color in enumerate(((0.15, 0.22, 0.047), (0.10, 0.175, 0.042),
                               (0.24, 0.28, 0.059), (0.33, 0.29, 0.106))):
        mesh.materials.append(common.simple_material(f"forest_grass_blade_{i}", color, 0.83))
    for i, poly in enumerate(mesh.polygons):
        poly.material_index = (i // 2) % 4

    tree = bpy.data.node_groups.new("Forest grass instances", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def attribute(name, data_type):
        node = tree.nodes.new("GeometryNodeInputNamedAttribute")
        node.data_type = data_type
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]

    source = tree.nodes.new("NodeGroupInput")
    split = tree.nodes.new("GeometryNodeSeparateGeometry")
    split.domain = "POINT"
    tree.links.new(source.outputs["Geometry"], split.inputs["Geometry"])
    tree.links.new(attribute("grass_point", "BOOLEAN"), split.inputs["Selection"])
    instances = tree.nodes.new("GeometryNodeInstanceOnPoints")
    tree.links.new(split.outputs["Selection"], instances.inputs["Points"])
    tree.links.new(split.outputs["Inverted"], instances.inputs["Instance"])
    tree.links.new(attribute("grass_rotation", "FLOAT_VECTOR"), instances.inputs["Rotation"])
    tree.links.new(attribute("grass_scale", "FLOAT_VECTOR"), instances.inputs["Scale"])
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(instances.outputs["Instances"], output.inputs["Geometry"])

    grass = bpy.data.objects.new("grass_cover", mesh)
    grass.modifiers.new("Grass tufts", "NODES").node_group = tree
    reg.add(grass, "grass", "ground", collection=COLLECTION,
            instances=len(points), blade_triangles=_triangles(mesh))


def _triangles(mesh):
    return sum(poly.loop_total - 2 for poly in mesh.polygons)


def _bounds(mesh):
    return tuple((min(v.co[i] for v in mesh.vertices), max(v.co[i] for v in mesh.vertices))
                 for i in range(3))


def _foliage(objects, black_background):
    for obj in objects:
        common.make_dithered(obj)
    materials = {mat for obj in objects for mat in obj.data.materials}
    for mat in materials:
        mat.surface_render_method = "DITHERED"
        mat.use_backface_culling = False
        if mat.name.split(".")[0] not in black_background:
            continue
        # These shipped JPEG atlases have no alpha channel. Their empty
        # texels are black, so recover coverage without another image.
        tree = mat.node_tree
        bsdf = tree.nodes.get("Principled BSDF")
        base = bsdf.inputs["Base Color"]
        if not base.is_linked:
            continue
        rgb = base.links[0].from_socket
        value = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(rgb, value.inputs["Color"])
        peak = _math(tree, "MAXIMUM", value.outputs["Red"], value.outputs["Green"])
        peak = _math(tree, "MAXIMUM", peak, value.outputs["Blue"])
        tree.links.new(_ramp(tree, peak, 0.011, 0.028), bsdf.inputs["Alpha"])


def _templates(family, asset, variants, cap, *, foliage=False, black=(), shape="plant"):
    source = f"ph_{family}_{asset}/{asset}_1k.gltf"
    imported = common.import_gltf(common.ASSETS / source)
    selected = [obj for obj in imported
                if obj.type == "MESH" and (not variants or obj.name.split(".")[0] in variants)]
    if not selected:
        raise ValueError(f"No matching meshes found in {source}")
    for obj in selected:
        obj.data.transform(obj.matrix_world)
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        triangles = _triangles(obj.data)
        if triangles > cap:
            bpy.context.view_layer.objects.active = obj
            decimate = obj.modifiers.new("Reduce template triangles", "DECIMATE")
            decimate.ratio = 0.96 * cap / triangles
            bpy.ops.object.modifier_apply(modifier=decimate.name)
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = _bounds(obj.data)
        height = zmax - zmin
        x, y = (xmin + xmax) / 2, (ymin + ymax) / 2
        if shape == "plant":
            # Ground the stem rather than the centre of an asymmetric canopy.
            roots = [v.co for v in obj.data.vertices if v.co.z < zmin + 0.06 * height]
            if roots:
                x, y = (sum(v[i] for v in roots) / len(roots) for i in range(2))
        obj.data.transform(Matrix.Translation((-x, -y, -zmin)))
        if shape == "shrub":
            # The low shrubs include thin lateral runners. Keep those variants
            # as low, wide shrubs without scaling up the runners with their height.
            nominal = min(2.25, max(0.90, 0.85 / height))
            spans = (xmax - xmin, ymax - ymin)
            horizontal = min(nominal, 1.85 / max(spans))
            obj.data.transform(Matrix.Diagonal((horizontal, horizontal, nominal, 1)))
    if foliage:
        _foliage(selected, black)
    for obj in selected:
        obj.name = f"_forest_ground_{obj.name}"
    for obj in reversed(imported):
        if obj not in selected:
            mesh = obj.data if obj.type == "MESH" else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
    common.to_templates(selected)
    return [(obj, source, _bounds(obj.data)) for obj in selected]


def _place(reg, template, name, kind, occlusion, location, yaw, scale, transform=None):
    original, source, _ = template
    obj = common.linked_copy(original, name, location, yaw, scale)
    if transform is not None:
        obj.matrix_world = obj.matrix_world @ transform
    return reg.add(obj, kind, occlusion, source=source, collection=COLLECTION)


def _candidate(rng):
    if rng.random() < 0.30:
        cam = rng.choice(PREVIEW_CAMERAS)
        angle = rng.uniform(0, math.tau)
        distance = rng.uniform(4, 25)
        return cam["x"] + distance * math.cos(angle), cam["y"] + distance * math.sin(angle)
    return rng.uniform(-98, 98), rng.uniform(-96, 98)


def _understory(reg, rng):
    ferns = _templates("plant", "fern_02", (), 4500, foliage=True)
    weeds = _templates("plant", "nettle_plant", {"nettle_plant_tall_a_LOD0",
                       "nettle_plant_medium_a_LOD0", "nettle_plant_small_b_LOD0"},
                       3900, foliage=True, black=("nettle_plant",))
    weeds += _templates("plant", "weed_plant_02", (), 3200, foliage=True, black=("weed_plant_02",))
    bushes = [
        _templates("shrub", asset, (), 11500, foliage=True, shape="shrub")
        for asset in ("shrub_01", "shrub_02", "shrub_03", "shrub_04")
    ]
    saplings = [
        _templates("tree", asset, variants, cap, foliage=True, black=("fir_sapling_medium_twigs",))
        for asset, variants, cap in (
            ("fir_sapling", {"fir_sapling_a", "fir_sapling_c"}, 19000),
            ("fir_sapling_medium", {"fir_sapling_medium_c_LOD0"}, 34000),
            ("pine_sapling_small", {"pine_sapling_small_a", "pine_sapling_small_c"}, 23000),
        )
    ]
    stems = defaultdict(list)
    for tree in F.trees():
        stems[math.floor(tree["x"] / 8), math.floor(tree["y"] / 8)].append(tree)
    outcrop = F.rocks()[:len(F.OUTCROP_ROCKS)]
    used = defaultdict(list)
    for kind, count, templates in (("fern", 400, [ferns]), ("weed", 150, [weeds]),
                                    ("bush", 180, bushes), ("sapling", 80, saplings)):
        for index in range(1, count + 1):
            template = rng.choice(rng.choice(templates))
            bounds = template[2]
            height = bounds[2][1]
            if kind == "sapling":
                scale = rng.uniform(1.5, 6.0) / height
            elif kind == "weed":
                scale = rng.uniform(0.12, 0.58) / height
            else:
                scale = rng.uniform(0.70, 1.60)
            radius = scale * math.hypot(*(max(map(abs, axis)) for axis in bounds[:2]))
            yaw = rng.uniform(0, 360)
            for _ in range(700):
                x, y = _candidate(rng)
                if max(abs(x), abs(y)) > 99:
                    continue
                if (F.clearing_dist(x, y) < -3.3 + radius
                        or F.track_dist(x, y) < ROAD_HALF_WIDTH + 0.33 + radius):
                    continue
                if not _structure_clear(x, y, 0.45 + radius):
                    continue
                if rng.random() > F.understory_density(x, y):
                    continue
                if any(math.hypot(x - r["x"], y - r["y"]) < 0.75 * r["scale"] + radius
                       for r in outcrop):
                    continue
                if kind == "sapling" or kind == "bush":
                    if kind == "sapling" and (
                        y < F.edge_y(x) - 1.5
                        or any(math.hypot(x - cam["x"], y - cam["y"]) < 8
                               for cam in PREVIEW_CAMERAS)
                    ):
                        continue
                    cx, cy = math.floor(x / 8), math.floor(y / 8)
                    nearby = (tree for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                              for tree in stems[cx + dx, cy + dy])
                    nearest = min((math.hypot(x - t["x"], y - t["y"]) for t in nearby),
                                  default=math.inf)
                    gap = max(1.25, 0.5 + radius * 0.52) if kind == "sapling" else 0.42 + radius * 0.55
                    if nearest < gap:
                        continue
                    if kind == "sapling" and nearest < 2.7 and rng.random() > 0.34:
                        continue
                    separation = 2.7 if kind == "sapling" else 0.85
                    if any(math.hypot(x - px, y - py) < separation for px, py in used[kind]):
                        continue
                    used[kind].append((x, y))
                break
            else:
                raise RuntimeError(f"Could not find an unobstructed site for {kind}_{index:03}")
            # Keep the placement stream for the bushes and saplings.
            if kind != "weed" or index % 2 == 1:
                number = (index + 1) // 2 if kind == "weed" else index
                _place(reg, template, f"{kind}_{number:03}", kind, "see_through",
                       (x, y, F.ground_z(x, y) - 0.02), yaw, scale)
    _tevy_understory(reg, stems, outcrop, (ferns[0], bushes[0][0]))


def _understory_patches(rng, stems, outcrop, *, bracken):
    target = 1500 if bracken else 2500
    plants = []
    occupied = defaultdict(list)
    spacing = 0.85 if bracken else 0.29

    def clear(x, y, radius):
        return (max(abs(x), abs(y)) < F.EXTENT - radius
                and y > F.edge_y(x) - 2
                and F.clearing_dist(x, y) > -2.0 + radius
                and F.track_dist(x, y) > ROAD_HALF_WIDTH + 0.35 + radius
                and _structure_clear(x, y, 0.65 + radius)
                and all(math.hypot(x - rock["x"], y - rock["y"]) > 1.15 * rock["scale"] + radius
                        for rock in outcrop))

    for attempt in range(6000):
        if len(plants) == target:
            return plants
        if attempt == 0:
            # A small patch on the outcrop apron where the rock footprint allows it.
            x = F.OUTCROP["cx"] + 0.78 * F.OUTCROP["r"]
            y = F.OUTCROP["cy"] + (0.20 if bracken else -0.23) * F.OUTCROP["r"]
        else:
            x, y = rng.uniform(-99, 99), rng.uniform(-73, 99)
        spread = rng.uniform(1.6, 3.9) if bracken else rng.uniform(0.65, 2.5)
        if not clear(x, y, 0):
            continue
        gx, gy = math.floor(x / 8), math.floor(y / 8)
        nearby = (tree for i in range(gx - 1, gx + 2) for j in range(gy - 1, gy + 2)
                  for tree in stems.get((i, j), ()))
        tree = min(nearby, key=lambda t: math.hypot(x - t["x"], y - t["y"]), default=None)
        spruce = tree is not None and tree["species"] == "spruce"
        bilberry_host = tree is not None and tree["species"] in {"beech", "oak", "pine"}
        # Bend the roughly 14 and 18 m waves to avoid straight bands of plants.
        noise = 0.58 + 0.22 * math.sin(x * 0.39 + math.cos(y * 0.33)) + 0.19 * math.cos(y * 0.45 - x * 0.17)
        density = F.understory_density(x, y)
        habitat = density**1.65 * (0.4 if spruce else 1) if bracken else (
            (0.35 + 0.65 * density) * (1 if bilberry_host else 0.34))
        if attempt and rng.random() > noise * habitat:
            continue
        remaining = target - len(plants)
        size = min(remaining, rng.randint(5 if bracken else 12, 30 if bracken else 36)) if attempt else 8
        if 0 < remaining - size < 5:
            size = remaining - 5
        patch = []
        for _ in range(size * 12):
            px, py = rng.gauss(x, spread), rng.gauss(y, spread)
            if math.hypot(px - x, py - y) > 2.35 * spread:
                continue
            scale = rng.uniform(0.7, 1.4) if bracken else rng.uniform(0.8, 1.3)
            if not clear(px, py, scale * (1.57 if bracken else 0.35)):
                continue
            distance = min(math.hypot(px - cam["x"], py - cam["y"]) for cam in PREVIEW_CAMERAS)
            if distance < 1.8:
                continue
            key = math.floor(px / spacing), math.floor(py / spacing)
            cx, cy = key
            if (any(math.hypot(px - ax, py - ay) < spacing for i in range(cx - 1, cx + 2)
                    for j in range(cy - 1, cy + 2) for ax, ay in occupied.get((i, j), ()))
                    or any(math.hypot(px - ax, py - ay) < spacing for _, ax, ay, *_ in patch)):
                continue
            lod = 0 if distance < 15 else 1 if distance < 50 else 2
            patch.append((key, px, py, scale, rng.uniform(0, math.tau), lod))
            if len(patch) == size:
                for key, px, py, scale, yaw, lod in patch:
                    occupied[key].append((px, py))
                    plants.append((px, py, scale, yaw, lod))
                break
    raise RuntimeError(f"Could only place {len(plants)} of {target} understory plants")


def _understory_lods(asset, fallback, caps, height):
    templates, sources = [], []
    for lod, cap in enumerate(caps):
        source = f"tevy_plant_{asset}/blender/lod{lod}.glb"
        path = common.ASSETS / source
        if path.is_file():
            imported = common.import_gltf(path)
            obj, = [item for item in imported if item.type == "MESH"]
            transform = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = Matrix.Identity(4)
            obj.data.transform(transform)
            for item in imported:
                if item != obj:
                    bpy.data.objects.remove(item, do_unlink=True)
        else:
            original, source, _ = fallback
            obj = original.copy()
            obj.data = original.data.copy()
            bpy.context.scene.collection.objects.link(obj)
        _foliage([obj], ())
        count = _triangles(obj.data)
        if count > cap:
            bpy.context.view_layer.objects.active = obj
            decimate = obj.modifiers.new("Reduce understory triangles", "DECIMATE")
            decimate.ratio = 0.96 * cap / count
            bpy.ops.object.modifier_apply(modifier=decimate.name)
        _, _, (zmin, zmax) = _bounds(obj.data)
        obj.data.transform(Matrix.Scale(height / (zmax - zmin), 4) @ Matrix.Translation((0, 0, -zmin)))
        obj.name = f"_forest_ground_{asset}_lod{lod}"
        common.to_templates([obj])
        templates.append(obj)
        sources.append(source)
    return templates, sources


def _understory_instance_nodes(name, templates):
    tree = bpy.data.node_groups.new(f"Forest {name} instances", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    points = tree.nodes.new("NodeGroupInput").outputs["Geometry"]
    output = tree.nodes.new("NodeGroupOutput")
    join = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(join.outputs["Geometry"], output.inputs["Geometry"])

    def attribute(name, data_type):
        node = tree.nodes.new("GeometryNodeInputNamedAttribute")
        node.data_type = data_type
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]

    lod_field = attribute("plant_lod", "INT")
    rotation = attribute("plant_rotation", "FLOAT_VECTOR")
    scale = attribute("plant_scale", "FLOAT")
    for lod, template in enumerate(templates):
        matches = tree.nodes.new("FunctionNodeCompare")
        matches.data_type = "INT"
        matches.operation = "EQUAL"
        tree.links.new(lod_field, matches.inputs["A"])
        matches.inputs["B"].default_value = lod
        geometry = tree.nodes.new("GeometryNodeObjectInfo")
        geometry.inputs["Object"].default_value = template
        instances = tree.nodes.new("GeometryNodeInstanceOnPoints")
        tree.links.new(points, instances.inputs["Points"])
        tree.links.new(matches.outputs["Result"], instances.inputs["Selection"])
        tree.links.new(geometry.outputs["Geometry"], instances.inputs["Instance"])
        tree.links.new(rotation, instances.inputs["Rotation"])
        tree.links.new(scale, instances.inputs["Scale"])
        tree.links.new(instances.outputs["Instances"], join.inputs["Geometry"])
    return tree


def _tevy_understory(reg, stems, outcrop, fallbacks):
    # Leave room for the existing grass and ground objects. Simplify the
    # detailed meshes once per LOD, keeping the supplied distant cards.
    for index, (name, kind, asset, height, caps) in enumerate((
        ("bracken", "fern", "bracken_fern", 0.97, (1600, 425, 72)),
        ("bilberry", "bilberry", "bilberry_bush", 0.36, (1100, 275, 88)),
    )):
        plants = _understory_patches(random.Random(F.SEED + 40 + index), stems, outcrop, bracken=index == 0)
        templates, sources = _understory_lods(asset, fallbacks[index], caps, height)
        counts = [_triangles(obj.data) for obj in templates]
        nodes = _understory_instance_nodes(name, templates)
        tiles = defaultdict(list)
        for x, y, scale, yaw, lod in plants:
            tiles[math.floor(x / 20), math.floor(y / 20)].append((x, y, scale, yaw, lod))
        for (i, j), tile in sorted(tiles.items()):
            tile_name = f"{name}_tile_{i}_{j}"
            ox, oy = 20 * i, 20 * j
            mesh = _mesh(tile_name, [(x - ox, y - oy, F.ground_z(x, y) - 0.025)
                                     for x, y, *_ in tile], [])
            lod_counts = [0, 0, 0]
            for *_, lod in tile:
                lod_counts[lod] += 1
            _attribute(mesh, "plant_lod", "INT", "value", [lod for *_, lod in tile])
            _attribute(mesh, "plant_rotation", "FLOAT_VECTOR", "vector",
                       [value for _, _, _, yaw, _ in tile for value in (0, 0, yaw)])
            _attribute(mesh, "plant_scale", "FLOAT", "value", [scale for _, _, scale, _, _ in tile])
            obj = bpy.data.objects.new(tile_name, mesh)
            obj.location = (ox, oy, 0)
            obj.modifiers.new("Understory instances", "NODES").node_group = nodes
            reg.add(obj, kind, "see_through", source=", ".join(s for s, n in zip(sources, lod_counts) if n),
                    collection=COLLECTION, instances=len(tile), lod_counts=lod_counts,
                    instance_triangles=sum(n * tris for n, tris in zip(lod_counts, counts)))


def _rocks(reg, rng):
    large = [
        _templates("rock", asset, variants, 16000, shape="centred")
        for asset, variants in (
            ("rock_moss_set_01", {f"rock_moss_set_01_rock{i:02}" for i in (1, 2, 4, 5, 6)}),
            ("rock_moss_set_02", {f"rock_moss_set_02_rock{i:02}" for i in (7, 10, 11, 13)}),
        )
    ]
    small = [
        _templates("rock", asset, (), 10500, shape="centred")[0]
        for asset in ("rock_07", "rock_09", "stone_01")
    ]
    hosts = []
    for i, rock in enumerate(F.rocks()):
        outcrop = rock["name"].startswith("rock_outcrop_")
        template = rng.choice(large[i % 2] if outcrop else small)
        scale, x, y = rock["scale"], rock["x"], rock["y"]
        width, depth, height = (hi - lo for lo, hi in template[2])
        if outcrop:
            # Broad interlocking slabs on the knoll, with buried bases.
            extent = 1.62 * scale
            horizontal = max(width, depth)
            sx = extent * max(0.73, width / horizontal) / width
            sy = extent * max(0.73, depth / horizontal) / depth
            sz = 0.85 * scale / height
            burial = 0.30 * scale
        else:
            sx = sy = scale / max(width, depth)
            sz = sx
            burial = 0.50 * height * sz
        transform = Matrix.Diagonal((sx, sy, sz, 1))
        obj = _place(reg, template, rock["name"], "rock", "opaque",
                     (x, y, F.ground_z(x, y) - burial), rock["yaw"], 1, transform)
        if outcrop or (scale > 0.9 and rng.random() < 0.43):
            hosts.append(obj)
    return hosts


def _bark_material():
    mat = bpy.data.materials.new("fallen_log_bark")
    tree = mat.node_tree
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    _surface_maps(tree, _polyhaven_maps(tree, "bark_brown_01", uv), 0.75)
    return mat


def _broken_wood_material():
    mat = bpy.data.materials.new("fallen_log_broken_wood")
    tree = mat.node_tree
    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    wave = tree.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.rings_direction = "Z"
    centered = _vector(tree, "ADD", uv, (-0.5, -0.5, 0))
    tree.links.new(centered, wave.inputs["Vector"])
    wave.inputs["Scale"].default_value = 8
    wave.inputs["Distortion"].default_value = 3.5
    bands = _mix(tree, wave.outputs["Fac"], (0.18, 0.106, 0.059, 1),
                 (0.37, 0.248, 0.138, 1))
    grain = _noise(tree, uv, 45, 4)["Fac"]
    color = _mix(tree, grain, bands, (0.10, 0.053, 0.029, 1), "MULTIPLY")
    bsdf = tree.nodes.get("Principled BSDF")
    tree.links.new(color, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.89
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.33
    bump.inputs["Distance"].default_value = 0.016
    tree.links.new(grain, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _procedural_log(reg, log, rng, bark, broken):
    x, y, length, diameter = (log[key] for key in ("x", "y", "length", "diameter"))
    z = F.ground_z(x, y)
    yaw = math.radians(log["yaw"])
    dx, dy = math.cos(yaw), math.sin(yaw)
    radius = diameter / 2
    sides = 13
    rings = max(7, math.ceil(length / 0.62))
    vertices, faces, uvs = [], [], []
    profile = [rng.uniform(0.85, 1.12) for _ in range(sides)]
    for i in range(rings + 1):
        t = i / rings
        along = (t - 0.5) * length
        mid = F.ground_z(x + along * dx, y + along * dy)
        before = F.ground_z(x + (along - 0.38) * dx, y + (along - 0.38) * dy)
        after = F.ground_z(x + (along + 0.38) * dx, y + (along + 0.38) * dy)
        r = radius * (1 - t * 0.31) * rng.uniform(0.94, 1.06)
        centre = (before + 2 * mid + after) / 4 + r * (0.88 - 0.10 * math.sin(math.pi * t))
        for j, variation in enumerate(profile):
            angle = j * math.tau / sides
            jagged = rng.uniform(-0.16, 0.16) if i in (0, rings) else 0
            cross = r * variation * math.cos(angle)
            vertices.append((along + jagged, cross, centre - z + r * variation * math.sin(angle)))
    for i in range(rings):
        for j in range(sides):
            nxt = (j + 1) % sides
            a, b = i * sides, (i + 1) * sides
            faces.append((a + j, a + nxt, b + nxt, b + j))
            u, v = i / rings * length / 1.65, j / sides
            du, dv = length / (1.65 * rings), 1 / sides
            uvs.extend(((u, v), (u, v + dv), (u + du, v + dv), (u + du, v)))
    for ring, sign in ((0, -1), (rings, 1)):
        first = ring * sides
        cap_center = Vector((0, 0, 0))
        for co in vertices[first:first + sides]:
            cap_center += Vector(co) / sides
        cap_center.x -= sign * rng.uniform(0.07, 0.18)
        center_idx = len(vertices)
        vertices.append(cap_center)
        for j in range(sides):
            pair = [j, (j + 1) % sides][::sign]
            faces.append((center_idx, *(first + k for k in pair)))
            uvs.append((0.5, 0.5))
            uvs.extend((0.5 + 0.45 * math.cos(k * math.tau / sides),
                        0.5 + 0.45 * math.sin(k * math.tau / sides)) for k in pair)
    mesh = _mesh(log["name"], vertices, faces)
    _uv_layer(mesh, uvs)
    mesh.materials.append(bark)
    mesh.materials.append(broken)
    for face in mesh.polygons:
        face.material_index = int(face.index >= sides * rings)
        face.use_smooth = face.material_index == 0
    obj = bpy.data.objects.new(log["name"], mesh)
    obj.location = (x, y, z)
    obj.rotation_euler.z = yaw
    return reg.add(obj, "log", "opaque", source="procedural + ph_texture_bark_brown_01",
                   collection=COLLECTION)


def _logs(reg, rng):
    templates = [
        _templates("tree", asset, (), 20000, shape="centred")[0]
        for asset in ("dead_tree_trunk", "dead_tree_trunk_02")
    ]
    bark, broken = _bark_material(), _broken_wood_material()
    hosts = []
    for index, log in enumerate(F.fallen_logs()):
        x, y, length, diameter = (log[key] for key in ("x", "y", "length", "diameter"))
        yaw = math.radians(log["yaw"])
        dx, dy = math.cos(yaw), math.sin(yaw)
        half = length / 2
        heights = [F.ground_z(x + half * dx * t, y + half * dy * t)
                   for t in (-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1)]
        slope = (heights[-1] - heights[0]) / length
        chord = [(heights[0] * (8 - i) + heights[-1] * i) / 8 for i in range(9)]
        relief = [a - b for a, b in zip(heights, chord)]
        if index % 3 != 2 and max(relief) - min(relief) < max(0.20, diameter * 0.47):
            template = templates[index % 2]
            width, depth, height = (hi - lo for lo, hi in template[2])
            # First fit the end-to-end slope, then allow shallow burial at
            # the high points and a natural gap where the real mesh curves.
            z = chord[4] + max(relief) * 0.62 - diameter * 0.18
            transform = (Matrix.Rotation(-math.atan(slope), 4, "Y") @
                         Matrix.Diagonal((length / width, diameter / depth, diameter / height, 1)))
            obj = _place(reg, template, log["name"], "log", "opaque",
                         (x, y, z), log["yaw"], 1, transform)
        else:
            obj = _procedural_log(reg, log, rng, bark, broken)
        if index % 2 == 0:
            hosts.append(obj)
    return hosts


def _stumps(reg, rng):
    templates = [
        _templates("tree", asset, (), 14500, shape="centred")[0]
        for asset in ("tree_stump_01", "tree_stump_02")
    ]
    sites = [t for t in F.trees() if t["dead"]]
    for i in range(1, 26):
        if sites and i % 3 == 0:
            tree = rng.choice(sites)
            angle = rng.uniform(0, math.tau)
            x, y = tree["x"] + 2.4 * math.cos(angle), tree["y"] + 2.4 * math.sin(angle)
            if (F.track_dist(x, y) < 3 or F.in_clearing(x, y, margin=-2)
                    or not _structure_clear(x, y, 1.15)):
                # Fall back to the general scatter if the snag is at an edge.
                tree = None
        else:
            tree = None
        if tree is None:
            while True:
                x, y = _candidate(rng)
                if (y > F.edge_y(x) and not F.in_clearing(x, y, margin=-2)
                        and F.track_dist(x, y) > 3 and _structure_clear(x, y, 1.1)):
                    break
        scale = rng.uniform(0.60, 1.15)
        z = F.ground_z(x, y)
        lower_side = min(F.ground_z(x + dx * scale, y + dy * scale)
                         for dx, dy in ((-0.55, 0), (0.55, 0), (0, -0.55), (0, 0.55)))
        z = min(z, lower_side) - 0.22 * scale
        _place(reg, rng.choice(templates), f"stump_{i:02}", "stump", "opaque",
               (x, y, z), rng.uniform(0, 360), scale)


def _moss(reg, rng, hosts):
    moss = _templates("plant", "moss_01", {f"moss_01_{i}_LOD0" for i in "abcdefg"},
                      100, foliage=True, black=("moss_01",))
    bpy.context.view_layer.update()
    for host in hosts:
        matrix = host.matrix_world
        inverse = matrix.inverted()
        down = (inverse.to_3x3() @ Vector((0, 0, -1))).normalized()
        normal_matrix = inverse.to_3x3().transposed()
        mesh = host.data
        surface = BVHTree.FromPolygons([v.co for v in mesh.vertices],
                                       [p.vertices[:] for p in mesh.polygons])
        bounds = _bounds(mesh)
        top = max((matrix @ v.co).z for v in mesh.vertices)
        vertices, faces, uvs = [], [], []
        clumps = 12 if host.name.startswith("log_") else 21
        origin = matrix.translation.copy()
        for _ in range(2):
            cx = rng.uniform(-0.27, 0.27)
            cy = rng.uniform(-0.19, 0.19)
            for _ in range(clumps):
                u, v = rng.gauss(cx, 0.085), rng.gauss(cy, 0.115)
                ax, ay = (lo + (0.5 + t) * (hi - lo) for t, (lo, hi) in zip((u, v), bounds))
                start = matrix @ Vector((ax, ay, 0))
                start.z = top + 0.5
                hit, normal, _, _ = surface.ray_cast(inverse @ start, down)
                if hit is None or (matrix @ hit).z < F.ground_z(start.x, start.y) + 0.085:
                    continue
                normal = (normal_matrix @ normal).normalized()
                if normal.z < 0.40:
                    continue
                loc = matrix @ hit - 0.005 * normal - origin
                transform = (Matrix.Translation(loc) @
                             Vector((0, 0, 1)).rotation_difference(normal).to_matrix().to_4x4() @
                             Matrix.Rotation(rng.uniform(0, math.tau), 4, "Z") @
                             Matrix.Scale(rng.uniform(1.6, 4.6), 4))
                template = rng.choice(moss)[0].data
                k = len(vertices)
                vertices.extend(transform @ vtx.co for vtx in template.vertices)
                faces.extend(tuple(k + i for i in face.vertices) for face in template.polygons)
                uvs.extend(tuple(item.uv) for item in template.uv_layers.active.data)
        if faces:
            name = f"moss_{host.name}"
            patch = _mesh(name, vertices, faces)
            _uv_layer(patch, uvs)
            patch.materials.append(moss[0][0].data.materials[0])
            obj = bpy.data.objects.new(name, patch)
            obj.location = origin
            reg.add(obj, "moss", "see_through", source=moss[0][1], collection=COLLECTION)


def build(reg):
    """Build the self-contained forest ground layer."""
    _terrain(reg)
    _grass(reg, random.Random(F.SEED + 30))
    _understory(reg, random.Random(F.SEED + 31))
    rocks = _rocks(reg, random.Random(F.SEED + 32))
    logs = _logs(reg, random.Random(F.SEED + 33))
    _stumps(reg, random.Random(F.SEED + 34))
    _moss(reg, random.Random(F.SEED + 35), rocks + logs)
