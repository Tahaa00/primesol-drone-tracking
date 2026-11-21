"""Ground, distant hills, forest bands and a few far silhouettes (Blender 5.2, headless).

Objects: ``ground`` (280 m square), ``terrain_outer`` (ring from the square edge to
HILLS_OUTER_R), ``forest_band_<sector>`` (8 merged tree meshes, vertex colours), and
``church_distant`` / ``farm_distant`` as far silhouettes. The same ``hill_height``
function drives the ring mesh, the tree bases and the far buildings.
"""

import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

import common
import layout

GROUND_HALF = 140.0
GROUND_Z = -0.005
RING_ANGLES = 360
RING_STEPS = 52
SECTORS = ("e", "ne", "n", "nw", "w", "sw", "s", "se")
HAZE = (0.10, 0.14, 0.16)

PREVIEW_CAMERAS = [
    dict(name="north", x=0, y=0, yaw=90, pitch=3),
    dict(name="field", x=-95, y=-95, yaw=45, pitch=6),
    dict(name="east", x=60, y=-30, yaw=-60, pitch=4),
]


# ---------------------------------------------------------------- height field
def _smooth(a, b, v):
    t = min(1.0, max(0.0, (v - a) / (b - a)))
    return t * t * (3 - 2 * t)


def hill_height(x, y):
    """Terrain height; exactly 0 (relative to GROUND_Z) up to HILLS_INNER_R."""
    r = math.hypot(x, y)
    if r <= layout.HILLS_INNER_R:
        return GROUND_Z
    ramp = _smooth(layout.HILLS_INNER_R, layout.HILLS_INNER_R + 300.0, r)
    big = 0.5 + 0.5 * noise.noise(Vector((x * 0.0016 + 11.0, y * 0.0016 + 3.0, 0.0)))
    mid = noise.noise(Vector((x * 0.006, y * 0.006, 5.2)))
    small = noise.noise(Vector((x * 0.02, y * 0.02, 9.1)))
    ridge = _smooth(0.40, 0.75, big)
    base = max(5.0, 10.0 + 24.0 * ridge + 9.0 * mid + 2.5 * small)
    taper = 1.0 - _smooth(780.0, layout.HILLS_OUTER_R, r)
    return GROUND_Z + ramp * base * taper


# ---------------------------------------------------------------- materials
def _grass_variation(name, base_key, tex_m, noise_scale, stops, haze=False):
    """Copy of the box-projected grass material with large-scale colour variation."""
    mat = common.pbr_material(base_key).copy()
    mat.name = name
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    link = next(l for l in links if l.to_socket == bsdf.inputs["Base Color"])
    src = link.from_socket
    links.remove(link)
    for n in nodes:
        if n.type == 'MAPPING':
            n.inputs["Scale"].default_value = (1 / tex_m,) * 3
    coord = next(n for n in nodes if n.type == 'TEX_COORD')
    nz = nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = noise_scale
    nz.inputs["Detail"].default_value = 5.0
    nz.inputs["Roughness"].default_value = 0.6
    links.new(coord.outputs["Object"], nz.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
    for i, (pos, col) in enumerate(stops):
        el = ramp.color_ramp.elements[0] if i == 0 else ramp.color_ramp.elements.new(pos)
        el.position = pos
        el.color = (*col, 1)
    links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs["Factor"].default_value = 1.0
    links.new(src, mix.inputs["A"])
    links.new(ramp.outputs["Color"], mix.inputs["B"])
    out = mix.outputs["Result"]
    if haze:
        geo = nodes.new("ShaderNodeNewGeometry")
        ln = nodes.new("ShaderNodeVectorMath")
        ln.operation = 'LENGTH'
        links.new(geo.outputs["Position"], ln.inputs[0])
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 500.0
        mr.inputs["From Max"].default_value = 900.0
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 0.4
        links.new(ln.outputs["Value"], mr.inputs["Value"])
        hz = nodes.new("ShaderNodeMix")
        hz.data_type = 'RGBA'
        links.new(mr.outputs["Result"], hz.inputs["Factor"])
        links.new(out, hz.inputs["A"])
        hz.inputs["B"].default_value = (*HAZE, 1)
        out = hz.outputs["Result"]
    links.new(out, bsdf.inputs["Base Color"])
    return mat


def _tree_material():
    mat = bpy.data.materials.new("M_tree_vcol")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    return mat


# ---------------------------------------------------------------- simple meshes
def _mesh_object(name, verts, faces, material, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(material)
    if smooth:
        try:
            mesh.shade_smooth()
        except Exception:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _ground(reg):
    h = GROUND_HALF
    verts = [(-h, -h, GROUND_Z), (h, -h, GROUND_Z), (h, h, GROUND_Z), (-h, h, GROUND_Z)]
    mat = _grass_variation("M_ground_meadow", "grass", 2.5, 0.035, [
        (0.0, (0.60, 0.75, 0.50)), (0.45, (0.80, 0.88, 0.62)), (0.6, (0.95, 0.95, 0.70)),
        (1.0, (1.05, 0.98, 0.68))])
    obj = _mesh_object("ground", verts, [(0, 1, 2, 3)], mat)
    reg.add(obj, "ground", "ground", collection="Terrain")


def _terrain_outer(reg):
    verts, faces = [], []
    for j in range(RING_ANGLES):
        th = 2 * math.pi * j / RING_ANGLES
        c, s = math.cos(th), math.sin(th)
        r_in = GROUND_HALF / max(abs(c), abs(s))
        for i in range(RING_STEPS + 1):
            r = r_in + (layout.HILLS_OUTER_R - r_in) * i / RING_STEPS
            x, y = r * c, r * s
            if i == 0:  # exactly on the ground square edge, flat
                verts.append((x, y, GROUND_Z))
            else:
                verts.append((x, y, hill_height(x, y)))
    n = RING_STEPS + 1
    for j in range(RING_ANGLES):
        j2 = (j + 1) % RING_ANGLES
        for i in range(RING_STEPS):
            faces.append((j * n + i, j * n + i + 1, j2 * n + i + 1, j2 * n + i))
    mat = _grass_variation("M_terrain_fields", "grass_field", 6.0, 0.008, [
        (0.0, (0.55, 0.78, 0.50)), (0.35, (0.80, 0.95, 0.60)), (0.55, (1.10, 1.05, 0.65)),
        (0.75, (1.45, 1.15, 0.62)), (1.0, (1.25, 0.95, 0.55))], haze=True)
    obj = _mesh_object("terrain_outer", verts, faces, mat, smooth=True)
    reg.add(obj, "hills", "ground", collection="Terrain")


# ---------------------------------------------------------------- tree templates
def _prism(n, r, z0, z1):
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for z in (z0, z1) for i in range(n)]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return v, f


def _cone(n, r, z0, z1):
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z0) for i in range(n)]
    v.append((0.0, 0.0, z1))
    f = [(i, (i + 1) % n, n) for i in range(n)]
    f.append(tuple(range(n - 1, -1, -1)))
    return v, f


def _ico(center, radii):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    v = [(center[0] + p.co.x * radii[0], center[1] + p.co.y * radii[1], center[2] + p.co.z * radii[2])
         for p in bm.verts]
    idx = {p: i for i, p in enumerate(bm.verts)}
    f = [tuple(idx[p] for p in face.verts) for face in bm.faces]
    bm.free()
    return v, f


def _assemble(parts):
    """parts: list of (verts, faces, tag) -> (V (n,3), faces, tag array)."""
    V, F, T = [], [], []
    for verts, faces, tag in parts:
        o = len(V)
        V.extend(verts)
        T.extend([tag] * len(verts))
        F.extend(tuple(i + o for i in f) for f in faces)
    return np.array(V, dtype=np.float64), F, np.array(T)


def _templates():
    conifer = _assemble([
        (*_prism(5, 0.025, 0.0, 0.14), 0),
        (*_cone(9, 0.22, 0.08, 0.56), 1), (*_cone(9, 0.17, 0.30, 0.79), 1), (*_cone(9, 0.115, 0.52, 1.0), 1)])
    blob_a = _assemble([
        (*_prism(5, 0.022, 0.0, 0.40), 0),
        (*_ico((0, 0, 0.66), (0.30, 0.30, 0.27)), 1), (*_ico((0.13, 0.08, 0.83), (0.19, 0.19, 0.17)), 1)])
    blob_b = _assemble([
        (*_prism(5, 0.022, 0.0, 0.36), 0),
        (*_ico((0, 0, 0.64), (0.26, 0.26, 0.30)), 1), (*_ico((-0.12, -0.06, 0.78), (0.18, 0.2, 0.2)), 1)])
    return dict(conifer=conifer, blob_a=blob_a, blob_b=blob_b)


CONIFER_COLS = [(0.008, 0.024, 0.014), (0.011, 0.030, 0.016), (0.007, 0.020, 0.014), (0.014, 0.027, 0.011)]
DECID_COLS = [(0.022, 0.050, 0.012), (0.030, 0.060, 0.014), (0.017, 0.040, 0.011), (0.040, 0.055, 0.013)]
TRUNK_COL = (0.030, 0.020, 0.014)


def _forest_sector(reg, k, templates, exclude):
    rng = random.Random(layout.SEED * 100 + k)
    a0, a1 = k * 360.0 / len(SECTORS) - 22.5, (k + 1) * 360.0 / len(SECTORS) - 22.5
    cands = []
    r_lo, r_hi = layout.FOREST_BAND_R
    for (spacing, rmin, rmax, band) in ((5.0, r_lo - 12, r_hi + 12, True), (9.0, 450.0, 860.0, False)):
        lim = int(rmax / spacing) + 1
        for gx in range(-lim, lim + 1):
            for gy in range(-lim, lim + 1):
                x = (gx + rng.random()) * spacing
                y = (gy + rng.random()) * spacing
                r = math.hypot(x, y)
                if not rmin <= r <= rmax:
                    continue
                ang = (math.degrees(math.atan2(y, x)) + 22.5) % 360.0 - 22.5
                if not a0 <= ang < a1:
                    continue
                cands.append((x, y, r, band))
    # coverage masks from noise (deterministic, same for every sector because coordinates are global)
    out_v, out_f, out_c = [], [], []
    count = 0
    for x, y, r, band in cands:
        if band:
            m = 0.5 + 0.5 * noise.noise(Vector((x * 0.012 + 40, y * 0.012 + 7, 1.3))) \
                + 0.15 * noise.noise(Vector((x * 0.05, y * 0.05, 3.3)))
            edge = min(_smooth(r_lo - 12, r_lo + 8, r), 1 - _smooth(r_hi - 8, r_hi + 12, r))
            if m < 0.38 or rng.random() > edge:
                continue
        else:
            m = 0.5 + 0.5 * noise.noise(Vector((x * 0.008 + 90, y * 0.008 + 5, 6.1)))
            if m < 0.78 or rng.random() > 0.8:
                continue
        if any(math.hypot(x - ex, y - ey) < er for ex, ey, er in exclude):
            continue
        conifer = rng.random() < (0.55 if band else 0.4)
        H = rng.uniform(12, 28) if band else rng.uniform(10, 22)
        sxy = rng.uniform(0.85, 1.2)
        yaw = rng.uniform(0, 2 * math.pi)
        z = hill_height(x, y) - 0.4
        key = "conifer" if conifer else rng.choice(("blob_a", "blob_b"))
        V, F, T = templates[key]
        c, s = math.cos(yaw), math.sin(yaw)
        P = np.empty_like(V)
        P[:, 0] = (V[:, 0] * c - V[:, 1] * s) * H * sxy + x
        P[:, 1] = (V[:, 0] * s + V[:, 1] * c) * H * sxy + y
        P[:, 2] = V[:, 2] * H + z
        palette = CONIFER_COLS if conifer else DECID_COLS
        col = np.array(rng.choice(palette)) * rng.uniform(0.85, 1.2)
        shade = 0.62 + 0.55 * np.clip(V[:, 2], 0, 1)
        C = np.where((T == 1)[:, None], col[None, :], np.array(TRUNK_COL)[None, :]) * shade[:, None]
        w = min(1.0, max(0.0, (r - 300.0) / 700.0)) * 0.55
        C = C * (1 - w) + np.array(HAZE)[None, :] * w
        o = len(out_v)
        out_v.extend(map(tuple, P))
        out_f.extend(tuple(i + o for i in f) for f in F)
        out_c.append(C)
        count += 1
    if count == 0:
        return 0
    name = f"forest_band_{SECTORS[k]}"
    obj = _mesh_object(name, out_v, out_f, _TREE_MAT)
    mesh = obj.data
    colors = np.concatenate(out_c, axis=0)
    attr = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    flat = np.concatenate([colors, np.ones((len(colors), 1))], axis=1).astype(np.float32).ravel()
    attr.data.foreach_set("color", flat)
    reg.add(obj, "forest_band", "opaque", collection="Terrain", trees=count)
    return count


# ---------------------------------------------------------------- far buildings
def _gable(bm, cx, cy, w, d, wall_h, roof_h, yaw, mats):
    m = Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(yaw, 4, 'Z')
    common.add_box(bm, (m @ Vector((0, 0, wall_h / 2 - 2.0))), (w, d, wall_h + 4.0), 0, yaw)
    hw, hd = w / 2, d / 2
    pts = [(-hw, -hd, wall_h), (hw, -hd, wall_h), (hw, hd, wall_h), (-hw, hd, wall_h),
           (0, -hd, wall_h + roof_h), (0, hd, wall_h + roof_h)]
    vs = [bm.verts.new(m @ Vector(p)) for p in pts]
    for idx in ((0, 1, 4), (2, 3, 5), (1, 2, 5, 4), (3, 0, 4, 5)):
        f = bm.faces.new([vs[i] for i in idx])
        f.material_index = 1
    # make roof face normals point outward
    for f in bm.faces:
        if f.material_index == 1:
            f.normal_update()


def _distant_buildings(reg):
    wall = common.simple_material("M_far_plaster", (0.55, 0.55, 0.52), 0.9)
    roof = common.simple_material("M_far_roof", (0.20, 0.10, 0.08), 0.9)
    ex = []
    # church with spire
    ang, r = math.radians(75), 520.0
    cx, cy = r * math.cos(ang), r * math.sin(ang)
    z = hill_height(cx, cy)
    bm = bmesh.new()
    _gable(bm, cx, cy, 9.0, 18.0, 7.0, 5.0, math.radians(20), None)
    tm = Matrix.Translation((cx - 7.0, cy - 6.0, 0)) @ Matrix.Rotation(math.radians(20), 4, 'Z')
    tc = tm @ Vector((0, 0, 8.0 - 2.0))
    common.add_box(bm, tc, (5.0, 5.0, 20.0), 0, math.radians(20))
    res = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=3.9, radius2=0.0, depth=17.0,
                                matrix=Matrix.Translation((tc.x, tc.y, 16.0 + 8.5)) @ Matrix.Rotation(math.radians(65), 4, 'Z'))
    for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    obj = common.obj_from_bmesh("church_distant", bm, [wall, roof])
    obj.location = (0, 0, z)
    reg.add(obj, "distant_building", "opaque", collection="Terrain")
    ex.append((cx, cy, 30.0))
    # farm cluster
    ang, r = math.radians(108), 470.0
    fx, fy = r * math.cos(ang), r * math.sin(ang)
    z = hill_height(fx, fy)
    bm = bmesh.new()
    _gable(bm, fx, fy, 14.0, 9.0, 5.0, 4.0, math.radians(15), None)
    _gable(bm, fx + 18, fy - 4, 22.0, 11.0, 6.0, 5.0, math.radians(15), None)
    _gable(bm, fx - 14, fy + 12, 9.0, 8.0, 4.0, 3.0, math.radians(30), None)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    obj = common.obj_from_bmesh("farm_distant", bm, [wall, roof])
    obj.location = (0, 0, z)
    reg.add(obj, "distant_building", "opaque", collection="Terrain")
    ex.append((fx + 3, fy, 35.0))
    return ex


# ---------------------------------------------------------------- build
_TREE_MAT = None


def build(reg):
    global _TREE_MAT
    noise.seed_set(layout.SEED)
    reg.collection("Terrain")
    _ground(reg)
    _terrain_outer(reg)
    exclude = _distant_buildings(reg)
    _TREE_MAT = _tree_material()
    templates = _templates()
    for k in range(len(SECTORS)):
        _forest_sector(reg, k, templates, exclude)
