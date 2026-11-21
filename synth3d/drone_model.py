"""Procedural UAV meshes (CC0) and assemblies from local airframe assets.

Coordinates are in metres, with +Y forward and +Z up. Motor-to-motor
diagonals exclude the propellers. All parts are parented to a central empty.
"""

import math
import random

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
import numpy as np

from dae_import import import_dae


_SHELL_COLORS = (
    (0.018, 0.020, 0.023),  # black
    (0.085, 0.091, 0.100),  # dark grey
    (0.72, 0.73, 0.71),    # white
    (0.36, 0.38, 0.41),    # light grey
)


def _material(name, color, roughness, metal=0.0):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metal
    return material


def _carbon_material():
    material = _material("Carbon fibre", (.028, .030, .034), .46)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    coords = nodes.new('ShaderNodeTexCoord')
    weave = nodes.new('ShaderNodeTexChecker')
    weave.inputs['Scale'].default_value = 850
    weave.inputs['Color1'].default_value = (.020, .023, .027, 1)
    weave.inputs['Color2'].default_value = (.034, .037, .041, 1)
    links.new(coords.outputs['Object'], weave.inputs['Vector'])
    roughness = nodes.new('ShaderNodeMapRange')
    roughness.inputs['To Min'].default_value = .41
    roughness.inputs['To Max'].default_value = .53
    links.new(weave.outputs['Fac'], roughness.inputs['Value'])
    shader = nodes['Principled BSDF']
    links.new(weave.outputs['Color'], shader.inputs['Base Color'])
    links.new(roughness.outputs['Result'], shader.inputs['Roughness'])
    return material


def _blur_material():
    material = _material("Rotor exposure", (.033, .036, .043), .6)
    material.surface_render_method = 'BLENDED'
    nodes, links = material.node_tree.nodes, material.node_tree.links
    uv = nodes.new('ShaderNodeTexCoord')
    radius = nodes.new('ShaderNodeVectorMath')
    radius.operation = 'DISTANCE'
    radius.inputs[1].default_value = (.5, .5, 0)
    links.new(uv.outputs['UV'], radius.inputs[0])
    fade = nodes.new('ShaderNodeValToRGB')
    fade.color_ramp.interpolation = 'EASE'
    falloff = ((0, .46), (.10, .28), (.19, .14), (.34, .14), (.44, .075), (.5, 0))
    elements = fade.color_ramp.elements
    elements.remove(elements[-1])
    for index, (position, opacity) in enumerate(falloff):
        stop = elements.new(position) if index else elements[0]
        stop.color = (opacity, opacity, opacity, 1)
    links.new(radius.outputs['Value'], fade.inputs['Fac'])
    links.new(fade.outputs['Color'], nodes['Principled BSDF'].inputs['Alpha'])
    return material


def _part(root, name, mesh, material, location):
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    root.users_collection[0].objects.link(obj)
    obj.parent = root
    obj.location = location
    return obj


def _mesh(root, name, verts, faces, material, location=(0, 0, 0), smooth_faces=()):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for index in smooth_faces:
        mesh.polygons[index].use_smooth = True
    return _part(root, name, mesh, material, location)


def _primitive(root, name, bm, material, location, smooth=False):
    if smooth:
        for face in bm.faces:
            face.smooth = len(face.verts) <= 4
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return _part(root, name, mesh, material, location)


def _box(root, name, location, size, bevel, material):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Diagonal((*size, 1)))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect='EDGES')
    return _primitive(root, name, bm, material, location)


def _cylinder(root, name, material, location, radius, height, *, top=None, axis=(0, 0, 1), sides=20):
    bm = bmesh.new()
    rotation = Vector((0, 0, 1)).rotation_difference(Vector(axis)).to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=radius,
                          radius2=radius if top is None else top, depth=height, matrix=rotation)
    return _primitive(root, name, bm, material, location, smooth=True)


def _tube(root, name, material, start, end, radius, top=None):
    start, end = Vector(start), Vector(end)
    axis = end - start
    return _cylinder(root, name, material, (start + end) / 2, radius, axis.length,
                     top=top, axis=axis, sides=12)


def _loft_faces(offset, n_rings, sides):
    faces = []
    for row in range(n_rings - 1):
        for col in range(sides):
            left = offset + row * sides + col
            right = offset + row * sides + (col + 1) % sides
            faces.append((left, right, right + sides, left + sides))
    faces.append(tuple(range(offset + sides - 1, offset - 1, -1)))
    faces.append(tuple(range(offset + (n_rings - 1) * sides, offset + n_rings * sides)))
    return faces


def _shell(root, name, sections, material):
    # The superellipse gives the shell rounded shoulders and a flatter belly.
    verts = []
    sides = 20
    for y, half_width, half_height, z in sections:
        for col in range(sides):
            angle = math.tau * col / sides
            x, h = math.cos(angle), -math.sin(angle)
            verts.append((half_width * math.copysign(abs(x) ** .62, x), y,
                          z + half_height * math.copysign(abs(h) ** .72, h)))
    faces = _loft_faces(0, len(sections), sides)
    return _mesh(root, name, verts, faces, material, smooth_faces=range(len(faces) - 2))


def _arm(root, name, mat, points, widths, heights):
    # Each section is a chamfered rectangle with its own width and height.
    profile = ((1, .55), (1, -.55), (.68, -1), (-.68, -1),
               (-1, -.55), (-1, .55), (-.68, 1), (.68, 1))
    dx, dy = points[-1][0] - points[0][0], points[-1][1] - points[0][1]
    length = math.hypot(dx, dy)
    ox, oy = dy / length, -dx / length
    verts = [(x + ox * u * w / 2, y + oy * u * w / 2, z + v * h / 2)
             for (x, y, z), w, h in zip(points, widths, heights) for u, v in profile]
    faces = _loft_faces(0, len(points), len(profile))
    return _mesh(root, name, verts, faces, mat)


def _blades(root, center, radius, count, phase, hand, material):
    # Span fraction, chord, sweep, and pitch. Chord and sweep are radius-relative.
    stations = ((.10, .10, 0, 29), (.23, .17, .009, 27), (.43, .19, .004, 19),
                (.66, .15, -.025, 13), (.86, .115, -.070, 9),
                (.97, .065, -.105, 6), (1, .022, -.112, 4))
    verts, faces, smooth = [], [], []
    sides = 8
    for blade in range(count):
        offset = len(verts)
        angle = math.tau * blade / count
        radial = Vector((math.cos(angle), math.sin(angle), 0))
        tangent = Vector((-math.sin(angle), math.cos(angle), 0))
        for span, chord, sweep, pitch in stations:
            pitch = math.radians(pitch) * hand
            for index in range(sides):
                section = math.tau * index / sides
                across = math.cos(section) * chord / 2
                thick = math.sin(section) * chord * .075
                pos = radial * span + tangent * (sweep * hand + across * math.cos(pitch))
                pos.z = across * math.sin(pitch) + thick
                verts.append(tuple(pos * radius))
        smooth.extend(range(len(faces), len(faces) + (len(stations) - 1) * sides))
        faces.extend(_loft_faces(offset, len(stations), sides))
    obj = _mesh(root, "Propeller", verts, faces, material, center, smooth)
    obj.rotation_euler.z = phase
    obj['rotor_part'] = 'blades'


def _blur_disc(root, center, radius, material):
    verts = [(math.cos(math.tau * i / 64) * radius, math.sin(math.tau * i / 64) * radius, 0)
             for i in range(64)]
    obj = _mesh(root, "Propeller blur", verts, [tuple(range(64))], material, center)
    uv = obj.data.uv_layers.new()
    for loop in obj.data.loops:
        x, y, _ = verts[loop.vertex_index]
        uv.data[loop.index].uv = (.5 + x / (2 * radius), .5 + y / (2 * radius))
    obj['rotor_part'] = 'blur'


def _rotors(root, hubs, radius, motor_radius, blades, rng, materials, exposed=False):
    trim, metal, prop, blur = (materials[key] for key in ('trim', 'metal', 'prop', 'blur'))
    for i, (x, y, z) in enumerate(hubs):
        _cylinder(root, "Motor mount", trim, (x, y, z), motor_radius * 1.10, motor_radius * .32)
        _cylinder(root, "Motor bell", metal, (x, y, z + motor_radius * .49),
                  motor_radius, motor_radius * .73, top=motor_radius * .93, sides=24)
        if exposed:
            for slot in range(8):
                angle = math.tau * slot / 8
                pos = (x + math.cos(angle) * motor_radius * .88,
                       y + math.sin(angle) * motor_radius * .88, z + motor_radius * .76)
                mark = _box(root, "Motor vent", pos, (motor_radius * .20, motor_radius * .12,
                            motor_radius * .24), motor_radius * .025, trim)
                mark.rotation_euler.z = angle
        top = z + motor_radius * .93
        _cylinder(root, "Propeller hub", prop, (x, y, top), motor_radius * .46, motor_radius * .39)
        _cylinder(root, "Shaft nut", metal, (x, y, top + motor_radius * .20),
                  motor_radius * .23, motor_radius * .17, top=motor_radius * .20, sides=6)
        phase = rng.uniform(0, math.tau)
        _blades(root, (x, y, top), radius, blades, phase, 1 if i % 2 else -1, prop)
        _blur_disc(root, (x, y, top), radius, blur)


def _camera(root, center, size, materials, *, ball):
    x, y, z = center
    trim, metal, glass = (materials[key] for key in ('trim', 'metal', 'glass'))
    if ball:
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=size)
        _primitive(root, "Gimbal ball", bm, trim, center, smooth=True)
        for side in (-1, 1):
            _cylinder(root, "Gimbal pivot", metal, (x + side * size * .90, y, z),
                      size * .37, size * .30, axis=(1, 0, 0), sides=16)
    else:
        _box(root, "Camera housing", center, (1.85 * size, 1.8 * size, 1.65 * size),
             .22 * size, trim)
    axis = (0, 1, -.16 if ball else .30)
    _cylinder(root, "Lens bezel", metal, (x, y + size * .83, z + axis[2] * size * .83),
              size * .64, size * .36, top=size * .58, axis=axis)
    _cylinder(root, "Lens glass", glass, (x, y + size * 1.02, z + axis[2] * size * 1.02),
              size * .46, size * .08, top=size * .42, axis=axis)


def _mavic(root, rng, m):
    _shell(root, "Moulded fuselage", (
        (-.094, .016, .010, .004), (-.089, .027, .017, .002), (-.069, .035, .021, .002),
        (-.022, .041, .022, .004), (.026, .044, .025, .003), (.065, .042, .024, .006),
        (.082, .033, .020, .010), (.092, .025, .012, .013), (.094, .018, .008, .013),
    ), m['shell'])
    _shell(root, "Belly panel", (
        (-.078, .015, .003, -.012), (-.059, .028, .008, -.014), (-.023, .033, .010, -.017),
        (.029, .034, .009, -.018), (.058, .027, .006, -.015), (.068, .021, .003, -.013),
    ), m['trim'])
    for side in (-1, 1):
        for i in range(5):
            vent = _box(root, "Cooling louvre", (side * .024, -.033 + i * .009, -.024),
                        (.012, .0022, .0017), .0005, m['metal'])
            vent.rotation_euler.z = side * .22
        _box(root, "Gimbal yoke", (side * .017, .074, -.021), (.007, .023, .026), .003, m['shell'])
        _cylinder(root, "Forward sensor", m['glass'], (side * .024, .086, .015),
                  .0045, .003, axis=(side * .23, 1, 0), sides=16)
    _camera(root, (0, .082, -.031), .0155, m, ball=True)

    hubs = []
    for fore in (1, -1):
        for side in (-1, 1):
            front = fore == 1
            x, y, z = side * (.115 if front else .105), (.122 if front else -.119), -.007
            start = (side * .032, .044 if front else -.048, .002 if front else -.002)
            elbow = (side * .057, .067 if front else -.078, -.005)
            hub = (x, y, z)
            _arm(root, "Folding arm", m['shell'], (start, elbow, hub),
                 (.025, .019, .014), (.017, .014, .010))
            _cylinder(root, "Arm hinge", m['trim'], start, .013, .018, sides=16)
            if front:
                _arm(root, "Landing leg", m['trim'], ((side * .096, .106, -.010),
                     (side * .103, .110, -.034), (side * .106, .114, -.041)),
                     (.014, .011, .009), (.016, .013, .010))
                _box(root, "Landing pad", (side * .106, .114, -.044), (.013, .019, .006), .002, m['trim'])
            else:
                _box(root, "Rear landing pad", (side * .024, -.061, -.024),
                     (.016, .024, .018), .004, m['trim'])
            hubs.append(hub)
    _rotors(root, hubs, .092, .013, 2, rng, m)


def _fpv(root, rng, m):
    carbon = _carbon_material()
    hubs = []
    for y in (.0884, -.0884):
        for x in (-.0884, .0884):
            hub = (x, y, -.008)
            _arm(root, "Carbon frame arm", carbon, ((x * .19, y * .19, -.010),
                 (x * .58, y * .58, -.010), (x, y, -.010)), (.027, .014, .020), (.005,) * 3)
            _box(root, "Motor wire sleeve", (x * .54, y * .54, -.006), (.039, .007, .002),
                 .0006, m['trim']).rotation_euler.z = math.atan2(y, x)
            hubs.append(hub)
    for z in (-.012, .012):
        _box(root, "Carbon frame plate", (0, 0, z), (.059, .090, .004), .0018, carbon)
    _box(root, "Electronics stack", (0, -.004, -.001), (.035, .045, .018), .002, m['trim'])
    _box(root, "Belly shield", (0, -.006, -.016), (.029, .042, .005), .0018, m['trim'])
    for x in (-.025, .025):
        for y in (-.037, .035):
            _cylinder(root, "Frame standoff", m['metal'], (x, y, 0), .0027, .028, sides=12)
            _cylinder(root, "Frame screw", m['metal'], (x, y, -.0144), .0023, .0015, sides=8)
        _box(root, "Camera side plate", (x * .68, .038, .003), (.004, .028, .025), .0018, carbon)
    _camera(root, (0, .044, .003), .0135, m, ball=False)
    _box(root, "Battery pack", (0, -.009, .026), (.034, .070, .024), .0035, m['shell'])
    for z in (.039, .014):
        _box(root, "Battery strap", (0, -.012, z), (.039, .017, .003), .001, m['trim'])
    for x in (-.019, .019):
        _box(root, "Battery strap", (x, -.012, .0265), (.003, .017, .024), .001, m['trim'])
    _box(root, "Strap buckle", (.012, -.012, .041), (.011, .019, .003), .001, m['metal'])
    _tube(root, "Battery lead", m['trim'], (.010, -.042, .024), (.016, -.056, .020), .0025)
    _tube(root, "Battery lead", m['trim'], (.016, -.056, .020), (.023, -.047, .009), .0025)
    _tube(root, "Receiver antenna", m['trim'], (0, -.041, .010), (0, -.064, .042), .0022, .0017)
    _rotors(root, hubs, .0635, .014, 3, rng, m, exposed=True)


def _hex(root, rng, m):
    _shell(root, "Upper shell", (
        (-.141, .047, .019, .016), (-.125, .081, .036, .011), (-.077, .107, .048, .012),
        (.048, .110, .048, .012), (.105, .086, .039, .008), (.139, .057, .025, .005),
        (.144, .035, .017, .005),
    ), m['shell'])
    _shell(root, "Equipment tray", (
        (-.119, .047, .008, -.031), (-.096, .076, .015, -.030), (-.052, .092, .017, -.031),
        (.046, .093, .016, -.031), (.106, .065, .013, -.026), (.123, .038, .007, -.021),
    ), m['trim'])
    _box(root, "Camera mount", (0, .075, -.051), (.067, .051, .025), .008, m['shell'])
    _camera(root, (0, .089, -.077), .028, m, ball=True)
    hubs = []
    for i in range(6):
        angle = math.tau * i / 6
        dx, dy = math.cos(angle), math.sin(angle)
        start, neck = (dx * .069, dy * .069, -.009), (dx * .140, dy * .140, -.004)
        hub = (dx * .45, dy * .45, .003)
        _arm(root, "Arm collar", m['shell'], (start, neck), (.060, .038), (.036, .026))
        _tube(root, "Rotor boom", m['metal'], neck, hub, .014, .010)
        _cylinder(root, "Boom end fairing", m['shell'], hub, .029, .022, top=.025)
        _cylinder(root, "Motor end cap", m['metal'], (hub[0], hub[1], -.009), .019, .004)
        for rotation in (0, math.tau / 3, 2 * math.tau / 3):
            screw = (hub[0] + .012 * math.cos(rotation), hub[1] + .012 * math.sin(rotation), -.011)
            _cylinder(root, "Motor screw", m['trim'], screw, .0026, .0015, sides=8)
        hubs.append(hub)
    for x in (-.111, .111):
        for y in (-.080, .082):
            _tube(root, "Skid strut", m['trim'], (x * .60, y * .62, -.030), (x, y, -.146), .007)
        _tube(root, "Landing skid", m['trim'], (x, -.150, -.146), (x, .154, -.146), .008)
        for side in (-1, 1):
            _tube(root, "Skid tip", m['trim'], (x, side * .150, -.146),
                  (x, side * .172, -.130), .008, .005)
    _rotors(root, hubs, .145, .024, 2, rng, m, exposed=True)


_BUILDERS = {'mavic': _mavic, 'fpv': _fpv, 'hex': _hex}


def set_prop_blur(root, enabled):
    """Switch between the solid blades and their spinning exposure discs."""
    for part in root.children:
        rotor_part = part.get('rotor_part')
        if rotor_part:
            hidden = enabled if rotor_part == 'blades' else not enabled
            part.hide_render = hidden
            part.hide_viewport = hidden


def build_drone(kind, seed, *, prop_blur=False):
    """Link a seeded drone to the active scene and return its central empty."""
    if kind not in _BUILDERS:
        raise ValueError(f"Unknown drone kind {kind!r}. Choose from {', '.join(_BUILDERS)}")
    rng = random.Random(seed)
    palette = _SHELL_COLORS[2:] if kind == 'hex' else _SHELL_COLORS
    root = bpy.data.objects.new(kind, None)
    bpy.context.scene.collection.objects.link(root)
    root.empty_display_size = .03
    materials = {
        'shell': _material("Matte polymer", rng.choice(palette), rng.uniform(.37, .50)),
        'trim': _material("Rubber and trim", (.019, .023, .028), .66),
        'metal': _material("Anodized motor metal", (.084, .091, .102), .34, .72),
        'prop': _material("Propeller nylon", (.035, .038, .044), .43),
        'glass': _material("Coated lens glass", (.016, .033, .047), .15, .28),
        'blur': _blur_material(),
    }
    _BUILDERS[kind](root, rng, materials)
    set_prop_blur(root, prop_blur)
    return root


def _placement(xyz, yaw=0, scale=1):
    return Matrix.Translation(xyz) @ Euler((0, 0, yaw)).to_matrix().to_4x4() @ Matrix.Scale(scale, 4)


def _x500(root, directory, carbon, motor, prop):
    # PX4 x500_base/model.sdf visual poses, relative to the base link (BSD-3-Clause).
    import_dae(directory / "NXP-HGD-CF.dae", root, carbon, _placement((0, 0, .025), math.pi))
    prop_meshes = {}
    for x, y in ((.174, -.174), (-.174, .174), (.174, .174), (-.174, -.174)):
        import_dae(directory / "5010Base.dae", root, motor, _placement((x, y, .032), -.45))
        import_dae(directory / "5010Bell.dae", root, motor, _placement((x, y, .028)))
        direction = "cw" if x * y > 0 else "ccw"
        pose = _placement((x - .022, y - .14638461538461536, .044), scale=.8461538461538461)
        if direction in prop_meshes:
            obj = bpy.data.objects.new(f"1345 {direction}", prop_meshes[direction])
            root.users_collection[0].objects.link(obj)
        else:
            bpy.ops.wm.stl_import(filepath=str(directory / f"1345_prop_{direction}.stl"))
            obj = bpy.context.selected_objects[0]
            obj.data.materials.append(prop)
            prop_meshes[direction] = obj.data
        obj.parent = root
        obj.matrix_local = pose


def _mesh_bounds(root):
    bpy.context.view_layer.update()
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for part in root.children:
        if part.type != 'MESH' or part.hide_render or not part.data.vertices:
            continue
        coords = np.empty(len(part.data.vertices) * 3, dtype=np.float32)
        part.data.vertices.foreach_get("co", coords)
        matrix = np.array(part.matrix_local)
        points = coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        lower = np.minimum(lower, points.min(axis=0))
        upper = np.maximum(upper, points.max(axis=0))
    return lower, upper


def sized_drone(kind, seed, wingspan, assets_root):
    """Build an airframe and return it with its original horizontal extent in metres."""
    if kind in _BUILDERS:
        root = build_drone(kind, seed)
    else:
        root = bpy.data.objects.new(kind, None)
        bpy.context.scene.collection.objects.link(root)
        carbon = _material("Dark carbon", (.023, .026, .031), .34)
        prop = _material("Dark nylon", (.034, .036, .04), .42)
        if kind == "x500":
            motor = _material("Motor alloy", (.11, .12, .13), .33, .65)
            _x500(root, assets_root / "px4_x500_base" / "meshes", carbon, motor, prop)
        elif kind == "cf2":
            import_dae(assets_root / "cf2_gym_pybullet_drones" / "cf2.dae", root, carbon)
        else:
            raise ValueError(f"Unknown drone model {kind!r}")
    lower, upper = _mesh_bounds(root)
    original_span = float(max((upper - lower)[:2]))
    if not math.isfinite(original_span) or original_span <= 0:
        raise ValueError(f"Cannot measure the horizontal mesh extent of {kind}")
    center = Vector((lower + upper) / 2)
    for part in root.children:
        part.location -= center
    root.scale = (wingspan / original_span,) * 3
    return root, original_span
