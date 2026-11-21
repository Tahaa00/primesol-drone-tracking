"""Street furniture, parked vehicles, and overhead lines for the village."""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

import common
import layout


PREVIEW_CAMERAS = [
    dict(name="street", x=-100, y=-2, yaw=5, pitch=12),
    dict(name="parking", x=40, y=-28, yaw=20, pitch=5),
    dict(name="wires", x=-15, y=-9, yaw=0, pitch=35),
]


def _import_asset(stem, pieces=None):
    source = f"ph_prop_{stem}/{stem}_1k.gltf"
    imported = common.import_gltf(common.ASSETS / source)
    meshes = {obj.name.partition(".")[0]: obj for obj in imported if obj.type == "MESH"}
    if pieces is None:
        pieces = tuple(meshes)
    selected = {name: meshes[name] for name in pieces}
    # Preserve the asset transforms even when the glTF uses a parent node.
    for obj in selected.values():
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
    selected_objects = set(selected.values())
    for obj in imported:
        if obj not in selected_objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    return source, selected


def _asset_template(stem, pieces=None, turn=0, anchor_at_base=False):
    source, parts = _import_asset(stem, pieces)
    if stem == "metal_trash_can":
        can, lid = parts[stem], parts[f"{stem}_lid"]
        rim = max((can.matrix_world @ vert.co).z for vert in can.data.vertices)
        lid_bottom = min(vert.co.z for vert in lid.data.vertices)
        lid.matrix_world = Matrix.Translation((can.location.x, 0, rim - lid_bottom - 0.012))
    if stem == "modular_street_seating":
        for name, offset in (("legs_single", 0.23), ("legs_double", -0.23), ("arm_rest_01", 0.23)):
            parts[name].location.x += offset
    bpy.context.view_layer.update()
    objects = list(parts.values())
    template = objects[0]
    if len(objects) > 1:
        with bpy.context.temp_override(active_object=template, selected_editable_objects=objects):
            bpy.ops.object.join()
    mesh = template.data
    mesh.transform(Matrix.Rotation(math.radians(turn), 4, "Z") @ template.matrix_world)
    template.matrix_world = Matrix.Identity(4)
    bottom = min(vert.co.z for vert in mesh.vertices)
    top = max(vert.co.z for vert in mesh.vertices)
    footprint = [vert.co for vert in mesh.vertices if not anchor_at_base or vert.co.z <= bottom + 0.02]
    x, y = [(min(p[i] for p in footprint) + max(p[i] for p in footprint)) / 2 for i in range(2)]
    mesh.transform(Matrix.Translation((-x, -y, -bottom)))
    template.name = f"_template_{stem}"
    common.make_dithered(template)
    common.to_templates([template])
    return template, source, top - bottom


def _place_assets(reg, stem, entries, kind, *, pieces=None, turn=0, height=None, z=0,
                  anchor_at_base=False, collection="Props"):
    template, source, native_height = _asset_template(stem, pieces, turn, anchor_at_base)
    scale = 1.0 if height is None else height / native_height
    for entry in entries:
        obj = common.linked_copy(template, entry["name"], (entry["x"], entry["y"], z), entry["yaw"], scale)
        reg.add(obj, kind, "opaque", source=source, collection=collection)


def _face(bm, vertices, material, smooth=False):
    face = bm.faces.new(vertices)
    face.material_index = material
    face.smooth = smooth


def _bridge(bm, first, last, materials, smooth=False):
    for i, material in enumerate(materials):
        j = (i + 1) % len(first)
        _face(bm, (first[i], first[j], last[j], last[i]), material, smooth)


def _tube(bm, points, radii, sides, material):
    axis = (points[-1] - points[0]).normalized()
    reference = Vector((0, 0, 1)) if abs(axis.z) < 0.9 else Vector((1, 0, 0))
    lateral = axis.cross(reference).normalized()
    circle = [(math.cos(math.tau * i / sides), math.sin(math.tau * i / sides)) for i in range(sides)]
    previous = None
    for i, (point, radius) in enumerate(zip(points, radii)):
        tangent = points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)]
        normal = tangent.normalized().cross(lateral)
        ring = [bm.verts.new(point + radius * (c * lateral + s * normal)) for c, s in circle]
        if previous is None:
            _face(bm, ring, material)
        else:
            _bridge(bm, previous, ring, [material] * sides, smooth=True)
        previous = ring
    _face(bm, previous, material)


def _cylinder(bm, start, end, r1, r2, material, sides=12):
    _tube(bm, [Vector(start), Vector(end)], (r1, r2), sides, material)


def _rounded_box(bm, center, size, material, radius):
    faces = common.add_box(bm, center, size, material)
    edges = {edge for face in faces for edge in face.edges}
    bmesh.ops.bevel(bm, geom=list(edges), offset=radius, segments=3, affect="EDGES")


def _finish_mesh(name, bm, materials):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    return common.obj_from_bmesh(name, bm, materials)


PAINT, GLASS, RUBBER, SILVER, TRIM, HEADLIGHT, TAILLIGHT = range(7)

# Fractional X stations are measured from the car centre, with +X at the nose.
# The cabin tuple defines the rear glass base, rear roof, front roof, front glass
# base, and roof height. Heights here are in metres.
CAR_PROFILES = {
    "car_01": (4.22, (-0.44, -0.34, 0.12, 0.29, 1.44)),  # hatchback
    "car_02": (4.58, (-0.46, -0.40, 0.13, 0.30, 1.46)),  # estate
    "car_03": (4.52, (-0.35, -0.22, 0.12, 0.32, 1.42)),  # sedan
    "car_04": (4.38, (-0.47, -0.44, 0.17, 0.32, 1.54)),  # compact van
}


def _car_body(bm, length, axles):
    # Width and shoulder height at each station, from rear bumper to front.
    profile = [(-0.50, 0.72, 0.73), (-0.46, 0.86, 0.84), (-0.32, 0.88, 0.88),
               (0.22, 0.88, 0.87), (0.39, 0.86, 0.79), (0.47, 0.83, 0.74), (0.50, 0.72, 0.67)]
    arch_radius, axle_z, sill_z = 0.35, 0.31, 0.27
    stations = {fraction * length for fraction, _, _ in profile}
    for axle in axles:
        for i in range(13):
            stations.add(axle + arch_radius * math.cos(math.pi * i / 12))
    previous = None
    section = iter(zip(profile, profile[1:]))
    (x0, w0, z0), (x1, w1, z1) = next(section)
    for x in sorted(stations):
        while x > x1 * length:
            (x0, w0, z0), (x1, w1, z1) = next(section)
        t = (x / length - x0) / (x1 - x0)
        width, top = w0 + t * (w1 - w0), z0 + t * (z1 - z0)
        distance = min(abs(x - axle) for axle in axles)
        bottom = sill_z
        if distance <= arch_radius + 1e-9:
            bottom = axle_z + math.sqrt(max(0, arch_radius**2 - distance**2))
        ring = [bm.verts.new((x, y, z)) for y, z in (
            (-width + 0.07, bottom), (-width, bottom + 0.035),
            (-width, top - 0.12), (-width + 0.08, top),
            (width - 0.08, top), (width, top - 0.12),
            (width, bottom + 0.035), (width - 0.07, bottom),
        )]
        if previous is None:
            _face(bm, ring, PAINT)
        else:
            _bridge(bm, previous, ring, [PAINT] * 7 + [TRIM], smooth=True)
        previous = ring
    _face(bm, previous, PAINT)
    common.add_box(bm, (0, 0, 0.37), (length - 0.25, 1.18, 0.26), TRIM)


def _car_cabin(bm, length, profile):
    rear, rear_roof, front_roof, front, roof_z = profile
    belt = 0.83
    pillars = [rear_roof, -0.12, 0.04, front_roof]
    stations = [(rear, belt + 0.025, 0.70)]
    for pillar in pillars:
        stations.extend([(pillar - 0.009, roof_z, 0.62), (pillar + 0.009, roof_z, 0.62)])
    stations.append((front, belt + 0.025, 0.70))
    previous = None
    for i, (x, top, width) in enumerate(stations):
        bevel = min(0.045, (top - belt) / 2)
        ring = [bm.verts.new((x * length, y, z)) for y, z in (
            (-0.755, belt), (-width - 0.04, top - bevel), (-width, top),
            (width, top), (width + 0.04, top - bevel), (0.755, belt),
        )]
        if previous is None:
            _face(bm, ring, PAINT)
        else:
            side = GLASS if i % 2 else PAINT
            roof = GLASS if i in (1, len(stations) - 1) else PAINT
            _bridge(bm, previous, ring, [side, PAINT, roof, PAINT, side, PAINT])
        previous = ring
    _face(bm, previous, PAINT)


def _build_cars(reg):
    detail_materials = [
        common.simple_material("M_car_glazing", (0.022, 0.034, 0.043), 0.22, 0.25),
        common.simple_material("M_car_tyres", (0.018, 0.017, 0.016), 0.86),
        common.simple_material("M_car_rims", (0.53, 0.55, 0.58), 0.27, 0.78),
        common.simple_material("M_car_trim", (0.029, 0.026, 0.025), 0.52),
        common.simple_material("M_car_headlight", (0.81, 0.86, 0.92), 0.2, 0.35),
        common.simple_material("M_car_taillight", (0.54, 0.012, 0.008), 0.24, 0.15),
    ]
    for entry in layout.CARS:
        length, profile = CAR_PROFILES[entry["name"]]
        paint = common.simple_material(f"M_{entry['name']}_paint", entry["color"], 0.3, 0.5)
        bm = bmesh.new()
        axles = (-0.30 * length, 0.31 * length)
        _car_body(bm, length, axles)
        _car_cabin(bm, length, profile)
        for side in (-1, 1):
            for x in axles:
                tyre = [Vector((x, side * y, 0.31)) for y in (0.70, 0.72, 0.865, 0.89)]
                _tube(bm, tyre, (0.28, 0.31, 0.31, 0.28), 24, RUBBER)
                _cylinder(bm, (x, side * 0.889, 0.31), (x, side * 0.900, 0.31), 0.19, 0.19, SILVER, 24)
                _cylinder(bm, (x, side * 0.899, 0.31), (x, side * 0.907, 0.31), 0.065, 0.065, TRIM)
            mirror_x = (profile[3] - 0.043) * length
            common.add_box(bm, (mirror_x, side * 0.79, 0.91), (0.085, 0.16, 0.045), TRIM)
            _rounded_box(bm, (mirror_x, side * 0.91, 0.94), (0.15, 0.15, 0.085), PAINT, 0.022)
            common.add_box(bm, (mirror_x - 0.077, side * 0.925, 0.94), (0.012, 0.11, 0.057), SILVER)
            _rounded_box(bm, (length / 2 - 0.045, side * 0.60, 0.65), (0.12, 0.25, 0.10), HEADLIGHT, 0.018)
            _rounded_box(bm, (-length / 2 + 0.04, side * 0.61, 0.71), (0.12, 0.23, 0.11), TAILLIGHT, 0.018)
        for end in (-1, 1):
            _rounded_box(bm, (end * length / 2, 0, 0.39), (0.065, 1.40, 0.15), TRIM, 0.026)
            common.add_box(bm, (end * (length / 2 + 0.033), 0, 0.43), (0.01, 0.45, 0.10), HEADLIGHT)
        common.add_box(bm, (length / 2 + 0.003, 0, 0.56), (0.018, 0.61, 0.07), TRIM)
        obj = _finish_mesh(entry["name"], bm, [paint, *detail_materials])
        obj.location = (entry["x"], entry["y"], 0)
        obj.rotation_euler.z = math.radians(entry["yaw"])
        reg.add(obj, "car", "opaque", collection="Vehicles")


# An offset arm lets the main line clear the side-line pole at the junction.
CROSSARM_OFFSET = 0.22
INSULATOR_OFFSETS = tuple(CROSSARM_OFFSET + offset for offset in (-0.73, 0, 0.73))
INSULATOR_Z = layout.CROSSARM_Z + 0.27


def _pole(name, materials):
    bm = bmesh.new()
    arm_z = layout.CROSSARM_Z
    _cylinder(bm, (0, 0, 0), (0, 0, layout.POLE_HEIGHT), 0.13, 0.10, 0)
    common.add_box(bm, (-0.09, CROSSARM_OFFSET, arm_z), (0.15, 1.8, 0.13), 0)
    brace = common.add_box(bm, (0, 0, 0), (0.065, 0.07, 1.0), 0)
    start = Vector((-0.09, 0, arm_z - 0.72))
    end = Vector((-0.09, INSULATOR_OFFSETS[-1], arm_z))
    transform = (Matrix.Translation((start + end) / 2)
                 @ (end - start).to_track_quat("Z", "Y").to_matrix().to_4x4()
                 @ Matrix.Diagonal((1, 1, (end - start).length, 1)))
    for vertex in {v for face in brace for v in face.verts}:
        vertex.co = transform @ vertex.co
    for offset in INSULATOR_OFFSETS:
        _cylinder(bm, (-0.09, offset, arm_z + 0.04), (-0.09, offset, INSULATOR_Z), 0.033, 0.028, 1)
        for z, radius in ((0.11, 0.068), (0.18, 0.061), (0.23, 0.053)):
            _cylinder(bm, (-0.09, offset, arm_z + z), (-0.09, offset, arm_z + z + 0.035), radius, radius * 0.75, 1)
    return _finish_mesh(name, bm, materials)


def _wire(bm, start, end, sag, radius):
    # Solve for the catenary parameter with the specified midspan sag. Service
    # drops use the same sag profile below a sloping chord.
    half_span = math.hypot(end.x - start.x, end.y - start.y) / 2
    low, high = 0.0, 1.0
    for _ in range(32):
        k = (low + high) / 2
        depth = half_span * 2 * math.sinh(k / 2)**2 / k
        if depth < sag:
            low = k
        else:
            high = k
    k = (low + high) / 2
    points = []
    for i in range(25):
        t = i / 24
        point = start.lerp(end, t)
        point.z -= sag * (1 - (math.sinh(k * (t - 0.5)) / math.sinh(k / 2))**2)
        points.append(point)
    _tube(bm, points, [radius] * len(points), 6, 0)


def _build_power_lines(reg):
    wood = common.pbr_material("wood_siding").copy()
    wood.name = "M_power_pole_wood"
    nodes, links = wood.node_tree.nodes, wood.node_tree.links
    # Stretch the grain vertically and mute the siding texture's plank relief.
    for node in nodes:
        if node.type == "MAPPING":
            node.inputs["Scale"].default_value.z *= 0.12
        elif node.type == "NORMAL_MAP":
            node.inputs["Strength"].default_value = 0.16
    base_color = nodes.get("Principled BSDF").inputs["Base Color"]
    tint = nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1
    tint.inputs[2].default_value = (0.23, 0.17, 0.13, 1)
    links.new(base_color.links[0].from_socket, tint.inputs[1])
    links.new(tint.outputs[0], base_color)
    ceramic = common.simple_material("M_power_insulator", (0.25, 0.17, 0.12), 0.32)
    conductor = common.simple_material("M_power_conductor", (0.031, 0.033, 0.035), 0.52, 0.4)
    rng = random.Random(layout.SEED)
    anchors = {}
    template = None
    for line, positions in layout.POWER_LINES.items():
        axis = Vector(positions[-1]) - Vector(positions[0])
        yaw = math.atan2(axis.y, axis.x)
        rotation = Matrix.Rotation(yaw, 3, "Z")
        line_anchors = []
        for i, (x, y) in enumerate(positions):
            name = f"pole_{line}_{i:02d}"
            location = Vector((x, y, 0))
            if template is None:
                template = obj = _pole(name, [wood, ceramic])
                obj.location = location
                obj.rotation_euler.z = yaw
            else:
                obj = common.linked_copy(template, name, location, math.degrees(yaw))
            reg.add(obj, "power_pole", "opaque", collection="PowerLines")
            insulators = [location + rotation @ Vector((-0.09, offset, INSULATOR_Z))
                          for offset in INSULATOR_OFFSETS]
            line_anchors.append(insulators)
            anchors[line, i] = insulators[1]
        for i, (start, end) in enumerate(zip(line_anchors, line_anchors[1:])):
            bm = bmesh.new()
            for first, last in zip(start, end):
                _wire(bm, first, last, rng.uniform(*layout.WIRE_SAG), layout.WIRE_RADIUS)
            obj = _finish_mesh(f"wire_{line}_{i:02d}", bm, [conductor])
            reg.add(obj, "wire", "see_through", collection="PowerLines")
    for line, pole_index, house, x, y, z in layout.SERVICE_DROPS:
        bm = bmesh.new()
        _wire(bm, anchors[line, pole_index], Vector((x, y, z)), rng.uniform(*layout.WIRE_SAG), 0.008)
        obj = _finish_mesh(f"wire_drop_{house}", bm, [conductor])
        reg.add(obj, "wire", "see_through", collection="PowerLines")


def build(reg):
    _build_cars(reg)
    _place_assets(reg, "covered_car", [layout.COVERED_CAR], "car", turn=90, collection="Vehicles")
    _place_assets(reg, "street_lamp_01", layout.STREET_LAMPS, "street_lamp",
                  height=5.5, z=layout.CURB_HEIGHT, anchor_at_base=True)
    _place_assets(reg, "street_lamp_02", layout.GARDEN_LAMPS, "street_lamp", anchor_at_base=True)
    _place_assets(reg, "painted_wooden_bench", layout.BENCHES, "bench", turn=90)
    _place_assets(reg, "modular_street_seating", [layout.BUS_STOP_SEAT], "bench", turn=180,
                  pieces=("seat", "seat_back", "back_support_l", "back_support_r", "legs_single",
                          "legs_double", "arm_rest_01", "crossbar"))
    _place_assets(reg, "metal_trash_can", layout.TRASH_CANS, "trash_can",
                  pieces=("metal_trash_can", "metal_trash_can_lid",
                          "metal_trash_can_handle_left", "metal_trash_can_handle_right"))
    _place_assets(reg, "utility_box_01", layout.UTILITY_BOXES, "utility_box", turn=90)
    _build_power_lines(reg)
