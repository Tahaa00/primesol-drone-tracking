"""Scene assets and flight geometry for the Blender generator."""

from dataclasses import dataclass
import math

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from drone_model import _material


def obj_from_bm(name, bm, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def add_seg(bm, p0, p1, r0, r1, sides=5):
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    M = Matrix.Translation((p0 + p1) / 2) @ Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=sides, radius1=r0, radius2=r1, depth=L, matrix=M)


def rand_unit(rng):
    while True:
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        if 0.01 < v.length <= 1:
            return v.normalized()


def add_leaf_cluster(rng, bm, c, radius, n, cw=0.10, ch=0.17):
    for _ in range(n):
        p = c + rand_unit(rng) * radius * rng.random() ** 0.5
        u = rand_unit(rng)
        v = u.cross(rand_unit(rng))
        if v.length < 1e-3:
            continue
        v.normalize()
        vs = [bm.verts.new(p + u * cw * s1 + v * ch * s2) for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        try:
            bm.faces.new(vs)
        except ValueError:
            pass


def build_tree(rng, name, base, height, leaf_scale, bark_mat, leaf_mat):
    bb, bl = bmesh.new(), bmesh.new()
    up = Vector((0, 0, 1))

    def branch(p, d, L, r0, level):
        segs = 4 if level < 3 else 2
        pos, dirn = p.copy(), d.copy()
        node_ids = sorted(rng.sample(range(1, segs), min(2, segs - 1))) if level < 3 else []
        for i in range(segs):
            dirn = (dirn + Vector((rng.gauss(0, .2), rng.gauss(0, .2), rng.gauss(0, .12)))).normalized()
            seg = L / segs
            ra, rb = r0 * (1 - i / segs * .75), r0 * (1 - (i + 1) / segs * .75)
            end = pos + dirn * seg
            add_seg(bb, pos, end, max(ra, .004), max(rb, .003), 4 if level >= 2 else 5)
            pos = end
            if level < 3 and i in node_ids:
                for _ in range(2 if level < 2 else 3):
                    cd = (dirn * .5 + rand_unit(rng) * .9 + up * .15).normalized()
                    if cd.z < -.15:
                        cd.z = -cd.z * .5
                    branch(pos, cd.normalized(), L * rng.uniform(.5, .65), rb * .7, level + 1)
            if level == 3:
                add_leaf_cluster(rng, bl, pos, .22 * leaf_scale, int(14 * leaf_scale))
        if level >= 2:
            add_leaf_cluster(rng, bl, pos, .30 * leaf_scale, int(18 * leaf_scale))

    # trunk
    pos = Vector(base)
    n = 6
    for i in range(n):
        nxt = pos + Vector((rng.gauss(0, .07), rng.gauss(0, .07), height / n))
        add_seg(bb, pos, nxt, .16 * (1 - i / n * .6), .16 * (1 - (i + 1) / n * .6), 6)
        pos = nxt
    # main branches
    nb = 9
    for k in range(nb):
        z = base[2] + height * rng.uniform(.4, .95)
        ang = rng.uniform(0, 2 * math.pi)
        tilt = math.radians(rng.uniform(40, 75))
        d = Vector((math.sin(tilt) * math.cos(ang), math.sin(tilt) * math.sin(ang), math.cos(tilt)))
        branch(Vector((base[0], base[1], z)), d, rng.uniform(2.2, 3.6), .045, 1)
    add_leaf_cluster(rng, bl, pos, .8, 60)
    ob = obj_from_bm(name + "_wood", bb, [bark_mat])
    ol = obj_from_bm(name + "_leaves", bl, [leaf_mat])
    return [ob, ol]


def _root(name, scene):
    obj = bpy.data.objects.new(name, None)
    scene.collection.objects.link(obj)
    return obj


def setup_world(scene, cfg, assets_root):
    hdr = cfg["hdri"]
    image = assets_root / f"ph_hdri_{hdr}" / f"{hdr}_2k.exr"
    world = bpy.data.worlds.new(hdr)
    world.use_nodes = True
    scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes.get("Background")
    background.inputs["Strength"].default_value = cfg["strength"]
    env = nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(image), check_existing=True)
    coord = nodes.new("ShaderNodeTexCoord")
    outgoing = nodes.new("ShaderNodeVectorMath")
    outgoing.operation = 'SCALE'
    outgoing.inputs["Scale"].default_value = -1
    rotation = nodes.new("ShaderNodeVectorRotate")
    rotation.rotation_type = 'Z_AXIS'
    rotation.inputs["Angle"].default_value = math.radians(cfg["rotation"])
    links.new(coord.outputs["Normal"], outgoing.inputs["Vector"])
    links.new(outgoing.outputs["Vector"], rotation.inputs["Vector"])
    links.new(rotation.outputs["Vector"], env.inputs["Vector"])
    links.new(env.outputs["Color"], background.inputs["Color"])

    # A broad fill gives EEVEE direct lighting and ground contact shadows.
    fill = bpy.data.lights.new("Daylight", 'SUN')
    sunset = hdr == "belfast_sunset"
    fill.energy = cfg["strength"] * (1.4 if sunset else 1.1)
    fill.color = (1, .78, .63) if sunset else (.85, .93, 1)
    fill.angle = math.radians(24 if sunset else 60)
    lamp = bpy.data.objects.new(fill.name, fill)
    scene.collection.objects.link(lamp)
    lamp.rotation_euler = (math.radians(63 if sunset else 32), 0, math.radians(40 - cfg["rotation"]))


def setup_ground(extent):
    material = _material("Ground", (.085, .103, .048), .95)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.2
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (.045, .055, .023, 1)
    ramp.color_ramp.elements[1].color = (.15, .15, .082, 1)
    links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
    grid = bmesh.new()
    bmesh.ops.create_grid(grid, x_segments=1, y_segments=1, size=extent)
    obj_from_bm("Ground", grid, [material])


def _import_tree(asset, root):
    old_objects = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(asset))
    bpy.context.view_layer.update()
    objects = sorted(set(bpy.data.objects) - old_objects, key=lambda obj: obj.name)
    # The pine pack has three variants laid out in a row. Variant A is at the origin.
    meshes = [obj for obj in objects if obj.type == 'MESH'
              and ("pine_sapling" not in asset.stem or obj.name.startswith("pine_sapling_small_a"))]
    if not meshes:
        raise ValueError(f"No tree mesh found in {asset}")
    matrices = [obj.matrix_world.copy() for obj in meshes]
    floor = min((mat @ Vector(point)).z for obj, mat in zip(meshes, matrices) for point in obj.bound_box)
    for obj, matrix in zip(meshes, matrices):
        obj.parent = root
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_local = Matrix.Translation((0, 0, -floor)) @ matrix
        for material in obj.data.materials:
            # Blended foliage is omitted from EEVEE data passes. Dithered
            # transparency keeps its alpha-mapped silhouette in the ID pass.
            if material and material.surface_render_method == 'BLENDED':
                material.surface_render_method = 'DITHERED'
    for obj in objects:
        if obj not in meshes:
            bpy.data.objects.remove(obj, do_unlink=True)


def setup_trees(scene, cfg, assets_root, rng, target_tree, horizontal_fov):
    trees, info = [], []
    kind = cfg["model"]
    # The 1.3 m pine model is set to a 2.3 m base height so its trunk and
    # canopy remain usable as foreground occluders from an eye-level camera.
    base_scale = 1.75 if kind == "pine_sapling_small" else 1.0
    if cfg["count"] and kind == "procedural":
        bark = _material("Bark", (.075, .043, .027), .9)
        leaves = _material("Leaves", (.043, .085, .021), .8)
    for index in range(cfg["count"]):
        root = _root(f"Tree {index + 1}", scene)
        if kind == "procedural":
            parts = build_tree(rng, root.name, (0, 0, 0), rng.uniform(3.2, 4.9), .9, bark, leaves)
            for obj in parts:
                obj.parent = root
        elif not trees:
            _import_tree(assets_root / f"ph_tree_{kind}" / f"{kind}_1k.gltf", root)
        else:
            for source in trees[0].children:
                part = source.copy()
                scene.collection.objects.link(part)
                part.parent = root
                part.matrix_local = source.matrix_local.copy()

        if target_tree and index == 0:
            azimuth = rng.uniform(-.09, .09) * horizontal_fov
            yaw = 0
        else:
            sign = -1 if index % 2 else 1
            azimuth = sign * rng.uniform(.36, .58) * horizontal_fov
            yaw = rng.uniform(0, math.tau)
        distance = cfg["distance_m"]
        root.location = (distance * math.sin(azimuth), distance * math.cos(azimuth), 0)
        root.rotation_euler.z = yaw
        root.scale = (cfg["scale"] * base_scale,) * 3
        trees.append(root)
        info.append({"model": kind, "location_m": list(root.location), "distance_m": distance,
                     "scale": cfg["scale"], "asset_scale": root.scale.x,
                     "azimuth_deg": math.degrees(azimuth),
                     "rotation_deg": math.degrees(yaw)})
    bpy.context.view_layer.update()
    return trees, info


def setup_camera(scene, cfg, clip_end):
    camera = bpy.data.cameras.new("Camera")
    camera.sensor_fit = 'HORIZONTAL'
    camera.angle = math.radians(cfg["fov_deg"])
    camera.clip_end = clip_end
    cam = bpy.data.objects.new(camera.name, camera)
    scene.collection.objects.link(cam)
    cam.location.z = cfg["height_m"]
    cam.rotation_euler = Euler((math.radians(90 + cfg["pitch"]), 0, 0))
    scene.camera = cam
    bpy.context.view_layer.update()
    return cam


def _trunk_ray(scene, cam, tree, flight_distance, frame_aspect, clearance):
    """Find a camera ray through solid bark of the selected foreground tree."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    max_y = math.tan(cam.data.angle / 2) * frame_aspect
    # Scan the central part of the view in camera coordinates around the tree's base.
    rotation = cam.rotation_euler.to_quaternion()
    trunk = rotation.inverted() @ (tree.location - cam.location)
    x_center = trunk.x / -trunk.z
    steps = [0, *(step for i in range(1, 21) for step in (-i * .047, i * .047))]
    lateral = [0, *(dx for i in range(1, 11) for dx in (-i * .004, i * .004))]
    for step in steps:
        for dx in lateral:
            ray = (rotation @ Vector((x_center + dx, step * max_y, -1))).normalized()
            hit, point, _, index, obj, _ = scene.ray_cast(depsgraph, cam.location, ray, distance=flight_distance * .96)
            if not hit or obj.parent != tree or index < 0:
                continue
            material = obj.material_slots[obj.data.polygons[index].material_index].material
            name = material.name.lower()
            if "leaves" in name or "twig" in name:
                continue
            anchor = cam.location + ray * flight_distance
            if anchor.z >= clearance:
                return anchor, list(point)
    raise ValueError("pass_behind needs a tree in the camera view and closer than drone.distance_m")


@dataclass
class Flight:
    anchor: Vector
    direction: int
    speed: float
    pivot: float
    exit_return: bool = False

    def state(self, time):
        if self.exit_return:
            distance = (self.pivot - abs(time - self.pivot)) * self.speed
            direction = self.direction if time <= self.pivot else -self.direction
        else:
            distance = (time - self.pivot) * self.speed
            direction = self.direction
        return self.anchor + Vector((self.direction * distance, 0, 0)), direction


def make_flights(scene, cam, trees, settings, n_frames, rng):
    cfg, clip = settings["drone"], settings["clip"]
    distance, speed, span = (cfg[key] for key in ("distance_m", "speed_mps", "wingspan_m"))
    mode, count = cfg["path_mode"], cfg["n_drones"]
    duration = (n_frames - 1) / clip["fps"]
    tangent = math.tan(cam.data.angle / 2)
    aspect = clip["height"] / clip["width"]
    rotation = cam.rotation_euler.to_quaternion()
    direction = rng.choice((-1, 1))
    flights, info = [], []
    if mode == "pass_behind":
        if not trees:
            raise ValueError("pass_behind requires trees.count >= 1")
        anchor, hit_point = _trunk_ray(scene, cam, trees[0], distance, aspect, span * .5)
    for index in range(count):
        slot = index - (count - 1) / 2
        lane_y = slot * min(.17 * tangent * aspect, max(.025, span / distance * 1.25))
        if mode == "pass_behind":
            pivot = round((n_frames - 1) * (.5 + slot * .24)) / clip["fps"]
            flight = Flight(anchor, direction, speed, pivot)
            extra = {"occluder": 1, "target_m": hit_point}
        elif mode == "exit_return":
            side = direction * (-1 if index % 2 else 1)
            pivot = duration / 2
            radius = span * .8
            shake_margin = distance * math.tan(math.radians(settings["camera"]["shake"] * 2))
            edge_margin = radius + shake_margin + 2 * distance * tangent / clip["width"]
            ray = Vector((side * (tangent - edge_margin / distance), lane_y, -1))
            # Set the base distance, then check that the turnaround actually clears the edge.
            anchor = cam.location + (rotation @ ray.normalized()) * distance
            depth = distance / ray.length
            required = tangent * depth - side * anchor.x + radius + shake_margin
            if speed * max(0, pivot - .5 / clip["fps"]) <= required:
                raise ValueError("exit_return needs more travel to leave frame: increase seconds or speed_mps")
            flight = Flight(anchor, side, speed, pivot, exit_return=True)
            extra = {}
        else:
            ray = Vector((slot * .24 * tangent, lane_y, -1))
            anchor = cam.location + (rotation @ ray.normalized()) * distance
            flight = Flight(anchor, direction, speed, duration / 2)
            extra = {}
        flights.append(flight)
        info.append({"anchor_m": list(flight.anchor), "direction": flight.direction,
                     "pivot_s": flight.pivot, **extra})
    return flights, info
