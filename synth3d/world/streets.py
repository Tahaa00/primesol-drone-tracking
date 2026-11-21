"""Streets part: roads, sidewalks, markings, driveways, lawns, fences, hedges.

Everything is positioned from layout.py. Textured slabs use box-projected PBR
materials (object coordinates, object origin = world origin), so no UVs needed.
"""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

import common
import layout

COLL = "Streets"
ROAD_THICK = 0.05
PAINT_Z = 0.005            # lane markings: 5 mm above the road
BAY_Z = 0.01               # parking bay lines: 1 cm above
LAWN_Z = 0.01
DRIVE_TOP = 0.02
CURB_W = 0.15

PREVIEW_CAMERAS = [
    dict(name="street", x=-80, y=-4.5, yaw=10, pitch=4),
    dict(name="junction_parking", x=20, y=-15, yaw=0, pitch=8),
    dict(name="gardens", x=-60, y=2, yaw=70, pitch=2),
]


# ---------------------------------------------------------------- helpers
def _slab(bm, rect, top, thick, mat=0):
    x0, y0, x1, y1 = rect
    common.add_box(bm, ((x0 + x1) / 2, (y0 + y1) / 2, top - thick / 2), (x1 - x0, y1 - y0, thick), mat)


def _strip(bm, p0, p1, width, z, mat=0):
    """Flat upward-facing rectangle along p0->p1."""
    d = Vector((p1[0] - p0[0], p1[1] - p0[1], 0))
    d.normalize()
    n = Vector((-d.y, d.x, 0)) * (width / 2)
    a, b = Vector((p0[0], p0[1], z)), Vector((p1[0], p1[1], z))
    vs = [bm.verts.new(v) for v in (a - n, b - n, b + n, a + n)]
    f = bm.faces.new(vs)
    f.material_index = mat
    return f


def _object(name, bm, mats):
    return common.obj_from_bmesh(name, bm, mats)


def _white():
    return common.simple_material("M_paint_white", (0.8, 0.8, 0.78), 0.55)


def _granite():
    return common.simple_material("M_curb_granite", (0.36, 0.36, 0.38), 0.7)


# ---------------------------------------------------------------- roads
def _build_roads(reg):
    asphalt = common.pbr_material("asphalt")
    for name, rect in layout.ROADS.items():
        bm = bmesh.new()
        _slab(bm, rect, 0.0, ROAD_THICK, 0)
        mats = [asphalt]
        if name == "parking_lot":
            mats.append(_white())
            x0, y0, x1, y1 = rect
            # bays: car centres at x=42,45,51 ... pitch 3 m; rows at y -19 and -34
            xs = [40.5 + 3 * k for k in range(7)]
            for ya, yb in ((-21.5, -16.5), (-36.5, -31.5)):
                for x in xs:
                    _strip(bm, (x, ya), (x, yb), 0.1, BAY_Z, 1)
                _strip(bm, (xs[0] - 0.05, yb), (xs[-1] + 0.05, yb), 0.1, BAY_Z, 1)
        obj = _object(name, bm, mats)
        reg.add(obj, "road", "ground", source="procedural", collection=COLL)


def _build_sidewalks(reg):
    paving = common.pbr_material("paving")
    granite = _granite()
    curbs = {
        "sidewalk_main_n": "s", "sidewalk_main_s_w": "ne", "sidewalk_main_s_e": "nw",
        "sidewalk_side_w": "e", "sidewalk_side_e": "w",
    }
    top, thick = layout.CURB_HEIGHT, 0.2
    for name, rect in layout.SIDEWALKS.items():
        x0, y0, x1, y1 = rect
        strips = []
        for side in curbs[name]:
            if side == "n":
                strips.append((x0, y1 - CURB_W, x1, y1)); y1 -= CURB_W
            elif side == "s":
                strips.append((x0, y0, x1, y0 + CURB_W)); y0 += CURB_W
            elif side == "e":
                strips.append((x1 - CURB_W, y0, x1, y1)); x1 -= CURB_W
            elif side == "w":
                strips.append((x0, y0, x0 + CURB_W, y1)); x0 += CURB_W
        bm = bmesh.new()
        _slab(bm, (x0, y0, x1, y1), top, thick, 0)
        for s in strips:
            _slab(bm, s, top, thick, 1)
        obj = _object(name, bm, [paving, granite])
        reg.add(obj, "sidewalk", "ground", source="procedural", collection=COLL)


def _build_markings(reg):
    bm = bmesh.new()
    dash, gap, width = 3.0, 6.0, 0.12
    for x0, y0, x1, y1 in layout.LANE_MARKINGS:
        total = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / total, (y1 - y0) / total
        s = 1.0
        while s + dash <= total:
            _strip(bm, (x0 + ux * s, y0 + uy * s), (x0 + ux * (s + dash), y0 + uy * (s + dash)), width, PAINT_Z)
            s += dash + gap
    obj = _object("lane_markings", bm, [_white()])
    reg.add(obj, "road", "ground", source="procedural", collection=COLL)


def _build_driveways(reg):
    gravel = common.pbr_material("gravel")
    for i, rect in enumerate(layout.DRIVEWAYS, 1):
        bm = bmesh.new()
        _slab(bm, rect, DRIVE_TOP, ROAD_THICK, 0)
        obj = _object(f"driveway_{i:02d}", bm, [gravel])
        reg.add(obj, "road", "ground", source="procedural", collection=COLL)


def _plane(bm, rect, z):
    x0, y0, x1, y1 = rect
    vs = [bm.verts.new(v) for v in ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))]
    bm.faces.new(vs)


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _build_lawns(reg):
    grass = common.pbr_material("grass")
    field_mat = common.pbr_material("grass_field")
    blockers = list(layout.ROADS.values()) + list(layout.SIDEWALKS.values())
    for i, rect in enumerate(layout.LAWNS, 1):
        for b in blockers:  # trim if a lawn would reach a road/sidewalk (layout keeps them apart)
            if _overlaps(rect, b):
                x0, y0, x1, y1 = rect
                if b[3] > y0 >= b[1]:
                    y0 = b[3]
                elif b[1] < y1 <= b[3]:
                    y1 = b[1]
                rect = (x0, y0, x1, y1)
        bm = bmesh.new()
        _plane(bm, rect, LAWN_Z)
        reg.add(_object(f"lawn_{i:02d}", bm, [grass]), "lawn", "ground", source="procedural", collection=COLL)
    bm = bmesh.new()
    _plane(bm, layout.FIELD, LAWN_Z)
    reg.add(_object("field_01", bm, [field_mat]), "field", "ground", source="procedural", collection=COLL)


# ---------------------------------------------------------------- picket fences
def _clip_pieces(pts, gap):
    """Split a polyline into straight pieces, removing a gap of `gap` m in the middle."""
    segs, total = [], 0.0
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        segs.append((a, b, total, total + L))
        total += L
    g0, g1 = total / 2 - gap / 2, total / 2 + gap / 2
    pieces = []
    for a, b, s0, s1 in segs:
        L = s1 - s0
        for lo, hi in ((s0, min(s1, g0)), (max(s0, g1), s1)):
            if hi - lo > 0.05:
                t0, t1 = (lo - s0) / L, (hi - s0) / L
                pieces.append(((a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                               (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)))
    return pieces


def _picket(bm, base, d, n, off, w=0.09, th=0.02, z0=0.05, h=1.1, shoulder=0.08):
    """Pointed picket: pentagon profile (along d, z) extruded `th` along n."""
    prof = [(-w / 2, z0), (w / 2, z0), (w / 2, h - shoulder), (0, h), (-w / 2, h - shoulder)]
    rings = []
    for o in (off, off + th):
        rings.append([bm.verts.new((base[0] + d[0] * u + n[0] * o, base[1] + d[1] * u + n[1] * o, z))
                      for u, z in prof])
    bm.faces.new(rings[0])
    bm.faces.new(rings[1][::-1])
    for i in range(5):
        j = (i + 1) % 5
        bm.faces.new((rings[0][i], rings[0][j], rings[1][j], rings[1][i]))


def _build_picket_fences(reg):
    mats = [common.simple_material("M_fence_white", (0.82, 0.81, 0.77), 0.7),
            common.simple_material("M_fence_weathered", (0.33, 0.26, 0.18), 0.92)]
    for i, pts in enumerate(layout.PICKET_FENCES, 1):
        bm = bmesh.new()
        for p0, p1 in _clip_pieces(pts, 1.2):
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            L = math.hypot(dx, dy)
            d, n = (dx / L, dy / L), (-dy / L, dx / L)
            yaw = math.atan2(dy, dx)
            nposts = max(1, math.ceil(L / 2.0))
            for k in range(nposts + 1):
                s = L * k / nposts
                common.add_box(bm, (p0[0] + d[0] * s, p0[1] + d[1] * s, 0.625), (0.09, 0.09, 1.25), 0, yaw)
            mid = (p0[0] + d[0] * L / 2 + n[0] * 0.035, p0[1] + d[1] * L / 2 + n[1] * 0.035)
            for z in (0.3, 0.8):
                common.add_box(bm, (mid[0], mid[1], z), (L, 0.04, 0.07), 0, yaw)
            count = max(1, math.ceil(L / 0.14))
            pitch = L / count
            for k in range(count):
                s = (k + 0.5) * pitch
                _picket(bm, (p0[0] + d[0] * s, p0[1] + d[1] * s), d, n, 0.055)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        obj = _object(f"fence_picket_{i:02d}", bm, [mats[(i - 1) % 2]])
        reg.add(obj, "fence", "see_through", source="procedural", collection=COLL)


# ---------------------------------------------------------------- chain-link fence
def _world_mesh(obj):
    """Copy of obj mesh in world space as a bmesh."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    return bm


def _bounds(bm):
    lo = Vector((min(v.co[i] for v in bm.verts) for i in range(3)))
    hi = Vector((max(v.co[i] for v in bm.verts) for i in range(3)))
    return lo, hi


def _build_chainlink(reg):
    path = common.ASSETS / "ph_prop_modular_chainlink_fence" / "modular_chainlink_fence_1k.gltf"
    imported = common.import_gltf(path)
    byname = {o.name: o for o in imported}
    seg_src, post_src = byname["modular_chainlink_fence_double"], byname["modular_chainlink_fence_post"]
    materials = list(seg_src.data.materials)
    post_idx = next(i for i, m in enumerate(materials) if "post" in m.name)

    seg = _world_mesh(seg_src)
    lo, hi = _bounds(seg)
    seg_len = hi.x - lo.x
    bmesh.ops.translate(seg, vec=(-lo.x, -(lo.y + hi.y) / 2, -lo.z + 0.0), verts=seg.verts)
    seg_mesh = bpy.data.meshes.new("_chainlink_seg")
    seg.to_mesh(seg_mesh)
    seg.free()

    post = _world_mesh(post_src)
    plo, phi = _bounds(post)
    bmesh.ops.translate(post, vec=(-(plo.x + phi.x) / 2, -(plo.y + phi.y) / 2, -plo.z), verts=post.verts)
    for f in post.faces:
        f.material_index = post_idx
    post_mesh = bpy.data.meshes.new("_chainlink_post")
    post.to_mesh(post_mesh)
    post.free()
    for o in imported:  # drop the imported originals, keep only our templates
        bpy.data.objects.remove(o, do_unlink=True)

    out = bmesh.new()
    tmp_mesh = bpy.data.meshes.new("_chainlink_tmp")

    def put(mesh, matrix):
        t = bmesh.new()
        t.from_mesh(mesh)
        bmesh.ops.transform(t, matrix=matrix, verts=t.verts)
        t.to_mesh(tmp_mesh)
        t.free()
        out.from_mesh(tmp_mesh)

    for pts in layout.CHAINLINK_FENCES:
        posts = []
        for a, b in zip(pts, pts[1:]):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, round(L / seg_len))
            step = L / n
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            for k in range(n):
                m = (Matrix.Translation((a[0] + ux * step * k, a[1] + uy * step * k, 0))
                     @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Diagonal((step / seg_len, 1, 1, 1)))
                put(seg_mesh, m)
            for k in range(n + 1):
                p = (round(a[0] + ux * step * k, 3), round(a[1] + uy * step * k, 3))
                if p not in posts:
                    posts.append(p)
        for p in posts:
            put(post_mesh, Matrix.Translation((p[0], p[1], 0)))
    mesh = bpy.data.meshes.new("fence_chainlink_01")
    out.to_mesh(mesh)
    out.free()
    for m in materials:
        mesh.materials.append(m)
    obj = bpy.data.objects.new("fence_chainlink_01", mesh)
    bpy.context.scene.collection.objects.link(obj)
    common.make_dithered(obj)
    reg.add(obj, "fence", "see_through", source="ph_prop_modular_chainlink_fence", collection=COLL)
    for m in (seg_mesh, post_mesh, tmp_mesh):
        bpy.data.meshes.remove(m)


# ---------------------------------------------------------------- hedges
def _leaf_material():
    key = "M_hedge_leaves"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    mat = bpy.data.materials.new(key)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    coord = nodes.new("ShaderNodeTexCoord")
    n1 = nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 22.0
    n1.inputs["Detail"].default_value = 7.0
    n1.inputs["Roughness"].default_value = 0.65
    n2 = nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 70.0
    n2.inputs["Detail"].default_value = 3.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.025, 0.055, 0.018, 1)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (0.075, 0.13, 0.03, 1)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.8
    bump.inputs["Distance"].default_value = 0.03
    links.new(coord.outputs["Object"], n1.inputs["Vector"])
    links.new(coord.outputs["Object"], n2.inputs["Vector"])
    links.new(n1.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(n2.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def _sample_path(pts, step=0.4):
    out = []  # (x, y, dx, dy)
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, math.ceil(L / step))
        for k in range(n):
            t = k / n
            out.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
    out.append(list(pts[-1]))
    res = []
    for i, p in enumerate(out):
        q0, q1 = out[max(i - 1, 0)], out[min(i + 1, len(out) - 1)]
        dx, dy = q1[0] - q0[0], q1[1] - q0[1]
        L = math.hypot(dx, dy)
        res.append((p[0], p[1], dx / L, dy / L))
    return res


def _build_hedges(reg):
    mat = _leaf_material()
    for i, (pts, h, t) in enumerate(layout.HEDGES, 1):
        rnd = random.Random(layout.SEED * 100 + i)
        a = t / 2
        profile = [(-a, 0), (-a, 0.35), (-a, 0.7), (-0.85 * a, 0.93), (-0.4 * a, 1.0),
                   (0.4 * a, 1.0), (0.85 * a, 0.93), (a, 0.7), (a, 0.35), (a, 0)]
        bm = bmesh.new()
        rings, s = [], 0.0
        prev = None
        phase = rnd.uniform(0, 6.28)
        for x, y, dx, dy in _sample_path(pts):
            if prev:
                s += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
            hh = h * (1 + 0.04 * math.sin(s * 0.7 + phase) + 0.025 * math.sin(s * 2.3))
            ring = []
            for j, (lat, zf) in enumerate(profile):
                bottom = zf == 0
                jit = 0.0 if bottom else 0.08
                lat_j = lat + rnd.uniform(-jit, jit)
                al = rnd.uniform(-jit, jit) * 0.6
                z = 0.0 if bottom else max(0.05, zf * hh + rnd.uniform(-jit, jit))
                ring.append(bm.verts.new((x - dy * lat_j + dx * al, y + dx * lat_j + dy * al, z)))
            rings.append(ring)
        k = len(profile)
        for r0, r1 in zip(rings, rings[1:]):
            for j in range(k):
                bm.faces.new((r0[j], r1[j], r1[(j + 1) % k], r0[(j + 1) % k]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        obj = _object(f"hedge_{i:02d}", bm, [mat])
        reg.add(obj, "hedge", "opaque", source="procedural", collection=COLL)


# ---------------------------------------------------------------- entry
def build(reg):
    _build_roads(reg)
    _build_sidewalks(reg)
    _build_markings(reg)
    _build_driveways(reg)
    _build_lawns(reg)
    _build_picket_fences(reg)
    _build_chainlink(reg)
    _build_hedges(reg)
