"""Forest world, part HORIZON: everything outside the detailed 220 x 220 m square (Blender 5.2, headless).

Objects (collection "Horizon"):
  terrain_horizon      ring mesh from the square border (|x|,|y| = 110) out to 900 m, rolling hills,
                       exactly ground_z() at the seam (overlaps the square 0.5 m, 5 cm below it)
  forest_far_<sector>  dense low-poly tree masses (merged, vertex colours, haze grows with distance)
  farm_far_01/02       small far farm cluster and church spire in the south beyond the meadow
The southern meadow opening (y < edge_y(x), widening to the south) stays open to ~255 m, then a far
tree line, then fields, then forest on the hills again. Same fixed layout every run (seeded).
"""

import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import forest_layout as fl  # noqa: E402

COLLECTION = "Horizon"
SQ = 110.0                       # half size of the detailed square (other part)
R_OUT = 900.0                    # outer radius of the ring
SEAM_OVERLAP = 0.5
SEAM_DROP = 0.05
ANGLES = 720
RADIAL = 56
SECTORS = ("e", "ne", "n", "nw", "w", "sw", "s", "se")
MEADOW_R = 255.0                 # meadow opening ends here, far tree line follows
TREELINE_R = 290.0
FIELD_R = 470.0                  # fields end, hill forest starts again in the south
HAZE = (0.30, 0.38, 0.47)        # linear RGB, close to the horizon sky colour
CONIFER_COLS = [(0.008, 0.020, 0.010), (0.010, 0.024, 0.012), (0.007, 0.018, 0.010), (0.011, 0.026, 0.010)]
DECID_COLS = [(0.018, 0.040, 0.008), (0.022, 0.046, 0.009), (0.014, 0.034, 0.007), (0.026, 0.050, 0.009),
              (0.030, 0.044, 0.008)]
TRUNK_COL = (0.012, 0.022, 0.011)

EXCLUDE = [(430.0 * math.cos(math.radians(-72)), 430.0 * math.sin(math.radians(-72)), 45.0),
           (600.0 * math.cos(math.radians(-99)), 600.0 * math.sin(math.radians(-99)), 25.0)]

PREVIEW_CAMERAS = [
    dict(name="cam_forest_edge", **{k: v for k, v in next(c for c in fl.CAMERAS if c["name"] == "cam_forest_edge").items()
                                     if k in ("x", "y", "z", "yaw", "pitch")}),
    dict(name="cam_clearing_center", **{k: v for k, v in next(c for c in fl.CAMERAS if c["name"] == "cam_clearing_center").items()
                                         if k in ("x", "y", "z", "yaw", "pitch")}),
    dict(name="seam_south", x=0.0, y=-105.0, z=round(fl.ground_z(0.0, -105.0) + 1.6, 3), yaw=90, pitch=3),
    dict(name="seam_north", x=0.0, y=105.0, z=round(fl.ground_z(0.0, 105.0) + 1.6, 3), yaw=-90, pitch=3),
    dict(name="seam_east", x=105.0, y=0.0, z=round(fl.ground_z(105.0, 0.0) + 1.6, 3), yaw=180, pitch=3),
    dict(name="topdown", x=0.0, y=0.0, z=1500.0, yaw=90, pitch=-90),
]


# ---------------------------------------------------------------- height field
def _smooth(a, b, v):
    t = min(1.0, max(0.0, (v - a) / (b - a)))
    return t * t * (3 - 2 * t)


def _n(x, y, scale, off):
    return noise.noise(Vector((x * scale + off, y * scale + off * 0.37, off * 0.11)))


def terrain_z(x, y):
    """Ground height everywhere; == forest_layout.ground_z on the square border and inside it."""
    cx, cy = max(-SQ, min(SQ, x)), max(-SQ, min(SQ, y))
    base = fl.ground_z(cx, cy)
    d = max(abs(x), abs(y)) - SQ
    if d <= 0:
        return base
    w = _smooth(0.0, 260.0, d)
    r = math.hypot(x, y)
    big = 0.5 + 0.5 * _n(x, y, 0.0016, 11.0)
    amp = 5.0 + 17.0 * _smooth(0.25, 0.75, big) + 6.0 * _n(x, y, 0.006, 5.2) + 1.5 * _n(x, y, 0.02, 9.1)
    ridge = 17.0 * _smooth(250.0, 650.0, y) * (0.65 + 0.35 * (0.5 + 0.5 * _n(x, y, 0.004, 3.3)))
    # the southern opening stays low and flat so the meadow and fields read as open land
    south = _smooth(0.30, 0.75, -y / max(r, 1.0)) * (1.0 - _smooth(380.0, 700.0, r))
    h = max(2.0, amp) * (1.0 - 0.72 * south) + ridge
    return base + w * (h * _smooth(110.0, 420.0, r) * 0.55 + h * 0.45 * _smooth(200.0, 700.0, r))


# ---------------------------------------------------------------- zones
def _edge_ext(x):
    return fl.edge_y(max(-SQ, min(SQ, x)))


def open_sd(x, y):
    """>0 inside the southern meadow opening (distance in m to its border), <0 in forest land."""
    return min(_edge_ext(x) - y, (SQ + 0.6 * max(0.0, -y - 66.0)) - abs(x))


def field_zone(x, y):
    """Soft 0..1: open meadow / fields (grass ground), 1 in the south opening up to FIELD_R and in a few
    patches of arable land far out."""
    r = math.hypot(x, y)
    sd = open_sd(x, y)
    o = _smooth(-6.0, 14.0, sd) * (1.0 - _smooth(FIELD_R, FIELD_R + 160.0, r))
    far = _smooth(0.60, 0.72, 0.5 + 0.5 * _n(x, y, 0.0022, 40.0)) * _smooth(360.0, 460.0, r)
    return max(o, far * 0.9)


# ---------------------------------------------------------------- materials
def _tex(nodes, path, non_color, scale_node=None):
    node = nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        node.image.colorspace_settings.name = "Non-Color"
    node.projection = 'BOX'
    node.projection_blend = 0.25
    return node


def _terrain_material():
    mat = bpy.data.materials.new("M_horizon_ground")
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    coord = nodes.new("ShaderNodeTexCoord")

    def mapping(scale, rot=0.0):
        m = nodes.new("ShaderNodeMapping")
        m.inputs["Scale"].default_value = (1 / scale,) * 3
        m.inputs["Rotation"].default_value = (0, 0, rot)
        links.new(coord.outputs["Object"], m.inputs["Vector"])
        return m

    def mix(a, b, fac, blend='MIX'):
        n = nodes.new("ShaderNodeMix")
        n.data_type = 'RGBA'
        n.blend_type = blend
        if isinstance(fac, (int, float)):
            n.inputs["Factor"].default_value = fac
        else:
            links.new(fac, n.inputs["Factor"])
        links.new(a, n.inputs["A"])
        if isinstance(b, tuple):
            n.inputs["B"].default_value = (*b, 1)
        else:
            links.new(b, n.inputs["B"])
        return n.outputs["Result"]

    ff = common.ASSETS / "ph_texture_forest_floor"
    fa = _tex(nodes, ff / "forest_floor_diff_1k.jpg", False)
    fb = _tex(nodes, ff / "forest_floor_diff_1k.jpg", False)
    m6, m37 = mapping(6.0), mapping(37.0, 0.6)
    links.new(m6.outputs["Vector"], fa.inputs["Vector"])
    links.new(m37.outputs["Vector"], fb.inputs["Vector"])
    forest_col = mix(fa.outputs["Color"], fb.outputs["Color"], 0.45)
    fr = _tex(nodes, ff / "forest_floor_rough_1k.jpg", True)
    links.new(m6.outputs["Vector"], fr.inputs["Vector"])
    fn = _tex(nodes, ff / "forest_floor_nor_gl_1k.jpg", True)
    links.new(m6.outputs["Vector"], fn.inputs["Vector"])
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.6
    links.new(fn.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(fr.outputs["Color"], bsdf.inputs["Roughness"])

    gf = common.ASSETS / "acg_tex_Grass004"
    ga = _tex(nodes, gf / "Grass004_1K-JPG_Color.jpg", False)
    gb = _tex(nodes, gf / "Grass004_1K-JPG_Color.jpg", False)
    m3, m17 = mapping(3.0), mapping(17.0, 1.1)
    links.new(m3.outputs["Vector"], ga.inputs["Vector"])
    links.new(m17.outputs["Vector"], gb.inputs["Vector"])
    grass_col = mix(ga.outputs["Color"], gb.outputs["Color"], 0.4)

    # meadow tint close by, patchwork of fields (voronoi cells) farther out
    geo = nodes.new("ShaderNodeNewGeometry")
    plen = nodes.new("ShaderNodeVectorMath")
    plen.operation = 'LENGTH'
    links.new(geo.outputs["Position"], plen.inputs[0])

    def range_(src, a, b, lo=0.0, hi=1.0):
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = a
        mr.inputs["From Max"].default_value = b
        mr.inputs["To Min"].default_value = lo
        mr.inputs["To Max"].default_value = hi
        links.new(src, mr.inputs["Value"])
        return mr.outputs["Result"]

    nz = nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.0
    nz.inputs["Detail"].default_value = 4.0
    links.new(mapping(45.0).outputs["Vector"], nz.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.70, 0.90, 0.50, 1)
    ramp.color_ramp.elements[1].color = (1.05, 1.02, 0.72, 1)
    links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 1.0
    links.new(mapping(120.0, 0.4).outputs["Vector"], vor.inputs["Vector"])
    sep = nodes.new("ShaderNodeSeparateColor")
    links.new(vor.outputs["Color"], sep.inputs["Color"])
    patch = nodes.new("ShaderNodeValToRGB")
    cr = patch.color_ramp
    cr.interpolation = 'CONSTANT'
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.75, 0.95, 0.48, 1)
    for pos, col in ((0.28, (0.85, 0.80, 0.45, 1)), (0.52, (0.42, 0.36, 0.26, 1)), (0.76, (0.90, 1.05, 0.55, 1))):
        el = cr.elements.new(pos)
        el.color = col
    links.new(sep.outputs["Red"], patch.inputs["Fac"])
    tint = mix(ramp.outputs["Color"], patch.outputs["Color"], range_(plen.outputs["Value"], 255.0, 330.0))
    tint = mix(tint, (0.30, 0.34, 0.18), range_(plen.outputs["Value"], 235.0, 295.0))   # shadowed ground in front of the tree line
    grass_t = mix(grass_col, tint, 1.0, 'MULTIPLY')

    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Mask"
    dark = mix(forest_col, (0.012, 0.022, 0.008), 0.72)
    base = mix(dark, grass_t, attr.outputs["Fac"])
    hz = mix(base, HAZE, range_(plen.outputs["Value"], 250.0, 1000.0, 0.0, 0.5))
    links.new(hz, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    return mat


def _tree_material():
    mat = bpy.data.materials.new("M_forest_far")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.95
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    return mat


# ---------------------------------------------------------------- terrain ring
def _ring(reg):
    n = RADIAL + 2
    verts = np.empty((ANGLES * n, 3))
    mask = np.zeros((ANGLES * n, 4))
    mask[:, 3] = 1.0
    for j in range(ANGLES):
        th = 2 * math.pi * j / ANGLES
        c, s = math.cos(th), math.sin(th)
        r_in = SQ / max(abs(c), abs(s))
        for i in range(n):
            if i == 0:                                   # 0.5 m under the square, 5 cm below it
                f = (SQ - SEAM_OVERLAP) / SQ
                x, y = r_in * f * c, r_in * f * s
                z = terrain_z(x, y) - SEAM_DROP
            else:
                k = i - 1
                r = r_in + (R_OUT - r_in) * (k / RADIAL) ** 1.6
                x, y = r * c, r * s
                z = terrain_z(x, y) - SEAM_DROP * max(0.0, 1.0 - k / 4.0)
            verts[j * n + i] = (x, y, z)
            mask[j * n + i, 0:3] = field_zone(x, y)   # equal RGB: the shader reads the attribute's Fac (= channel mean)
    faces = []
    for j in range(ANGLES):
        j2 = (j + 1) % ANGLES
        for i in range(n - 1):
            faces.append((j * n + i, j * n + i + 1, j2 * n + i + 1, j2 * n + i))
    mesh = bpy.data.meshes.new("terrain_horizon")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()
    a = mesh.color_attributes.new("Mask", 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set("color", mask.astype(np.float32).ravel())
    mesh.materials.append(_terrain_material())
    obj = bpy.data.objects.new("terrain_horizon", mesh)
    bpy.context.scene.collection.objects.link(obj)
    # make sure normals point up (winding depends on the ring direction)
    if mesh.polygons[0].normal.z < 0:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        bm.free()
    reg.add(obj, "terrain", "ground", collection=COLLECTION)


# ---------------------------------------------------------------- tree templates (unit height)
def _prism(n, r, z0, z1):
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for z in (z0, z1) for i in range(n)]
    f = []
    for i in range(n):
        a, b = i, (i + 1) % n
        f += [(a, b, n + b), (a, n + b, n + a)]
    return v, f


def _cone(n, r, z0, z1):
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z0) for i in range(n)]
    v.append((0.0, 0.0, z1))
    f = [(i, (i + 1) % n, n) for i in range(n)]
    f += [(0, i + 1, i) for i in range(1, n - 1)]
    return v, f


def _lump(n, ox, oy, zc, r, hz_up, hz_dn, ph=0.0):
    """Small crown lump: apex, 2 rings, apex (4n tris)."""
    ring = lambda rr, z, p: [(ox + rr * math.cos(2 * math.pi * (i + p) / n), oy + rr * math.sin(2 * math.pi * (i + p) / n), z)
                             for i in range(n)]
    v = [(ox, oy, zc + hz_up)] + ring(0.72 * r, zc + 0.5 * hz_up, ph) + ring(r, zc - 0.15 * hz_dn, ph + 0.5) + [(ox, oy, zc - hz_dn)]
    f = []
    for i in range(n):
        i2 = (i + 1) % n
        f.append((0, 1 + i, 1 + i2))
        f += [(1 + i, 1 + n + i, 1 + i2), (1 + i2, 1 + n + i, 1 + n + i2)]
        f.append((len(v) - 1, 1 + n + i2, 1 + n + i))
    return v, f, (ox, oy, zc)


def _fix_winding(v, f, centre):
    out = []
    c = np.array(centre)
    P = np.array(v)
    for a, b, d in f:
        nrm = np.cross(P[b] - P[a], P[d] - P[a])
        cen = (P[a] + P[b] + P[d]) / 3 - c
        out.append((a, b, d) if float(nrm @ cen) >= 0 else (a, d, b))
    return out


def _assemble(parts):
    """parts: [(verts, faces, tag, centre)] -> V (n,3), F (m,3), tag per vertex."""
    V, F, T = [], [], []
    for verts, faces, tag, centre in parts:
        o = len(V)
        faces = _fix_winding(verts, faces, centre)
        V.extend(verts)
        T.extend([tag] * len(verts))
        F.extend((a + o, b + o, d + o) for a, b, d in faces)
    return np.array(V, float), np.array(F, int), np.array(T)


def _clumps(skirt_r, skirt_h, lumps):
    parts = [(*_cone(5, skirt_r, 0.0, skirt_h), 0, (0, 0, skirt_h / 2))]
    for (ox, oy, zc, r, up, dn) in lumps:
        v, f, c = _lump(5, ox, oy, zc, r, up, dn, ph=0.3 * (len(parts) % 3))
        parts.append((v, f, 1, c))
    return _assemble(parts)


def _templates():
    conifer = _assemble([
        (*_prism(4, 0.014, 0.0, 0.25), 0, (0, 0, 0.1)),
        (*_cone(7, 0.17, 0.18, 0.66), 1, (0, 0, 0.35)),
        (*_cone(7, 0.13, 0.38, 0.85), 1, (0, 0, 0.58)),
        (*_cone(7, 0.085, 0.60, 1.0), 1, (0, 0, 0.78)),
    ])
    beech_a = _clumps(0.14, 0.40, [(0, 0, 0.62, 0.30, 0.34, 0.32), (0.16, 0.05, 0.50, 0.20, 0.22, 0.22),
                                   (-0.12, -0.08, 0.80, 0.18, 0.20, 0.18)])
    beech_b = _clumps(0.14, 0.40, [(0, 0, 0.60, 0.28, 0.38, 0.30), (-0.17, 0.06, 0.48, 0.19, 0.20, 0.20),
                                   (0.10, 0.13, 0.82, 0.16, 0.18, 0.16)])
    oak = _clumps(0.17, 0.38, [(0, 0, 0.56, 0.36, 0.28, 0.26), (0.20, -0.10, 0.50, 0.22, 0.20, 0.20),
                               (-0.18, 0.10, 0.64, 0.22, 0.22, 0.22)])
    birch = _clumps(0.09, 0.42, [(0, 0, 0.66, 0.17, 0.34, 0.34), (0.06, 0.04, 0.88, 0.12, 0.16, 0.14),
                                 (-0.06, -0.04, 0.50, 0.14, 0.14, 0.14)])
    return dict(conifer=conifer, beech=beech_a, beech2=beech_b, oak=oak, birch=birch)


# ---------------------------------------------------------------- far forest
def _sector_of(x, y):
    ang = (math.degrees(math.atan2(y, x)) + 22.5) % 360.0
    return int(ang // 45) % 8


def _candidates():
    """Jittered-grid tree positions with a density mask; returns list of (x, y, r, kind) per sector."""
    rng = random.Random(fl.SEED * 31 + 7)
    out = [[] for _ in SECTORS]
    bands = ((SQ + 2.0, 200.0, 5.5), (200.0, 320.0, 7.5), (320.0, R_OUT - 20.0, 12.0))
    for (r0, r1, sp) in bands:
        lim = int(r1 / sp) + 1
        for gx in range(-lim, lim + 1):
            for gy in range(-lim, lim + 1):
                x = (gx + rng.random()) * sp
                y = (gy + rng.random()) * sp
                r = math.hypot(x, y)
                if not r0 <= r < r1:
                    continue
                if max(abs(x), abs(y)) < SQ + 1.0:
                    continue
                if any(math.hypot(x - ex, y - ey) < er for ex, ey, er in EXCLUDE):
                    continue
                sd = open_sd(x, y)
                p = 1.0
                if sd > -3.0:                               # inside / next to the meadow opening
                    if r < MEADOW_R:
                        continue
                    if r < TREELINE_R:
                        p = 0.97                            # far tree line closing the meadow
                    elif r < FIELD_R:
                        continue                            # open fields
                    else:
                        p = 0.5
                else:
                    holes = _n(x, y, 0.011, 20.0)
                    if r < 300.0:
                        p = 0.0 if holes < -0.42 else 0.98  # a few glades keep the mass from looking solid
                    else:
                        p = 0.60 + 0.38 * _smooth(-0.1, 0.4, holes) if field_zone(x, y) < 0.5 else 0.0
                    # the edge facing the meadow gets a soft ragged border
                    if -14.0 < sd <= -3.0:
                        p *= 0.55 + 0.45 * _smooth(-14.0, -3.0, sd)
                if rng.random() > p:
                    continue
                out[_sector_of(x, y)].append((x, y, r, rng.random()))
    return out


def _add_forest(reg, mat):
    tpl = _templates()
    cands = _candidates()
    rng = random.Random(fl.SEED * 77)
    total = 0
    for k, lst in enumerate(cands):
        if not lst:
            continue
        Vs, Fs, Cs = [], [], []
        off = 0
        for x, y, r, u in lst:
            z0 = terrain_z(x, y) - 0.4
            north = _smooth(20.0, 160.0, y)
            conifer = rng.random() < 0.38 + 0.25 * north + (0.08 if r > 320 else 0.0)
            if conifer:
                key = "conifer"
            else:
                key = rng.choices(("beech", "beech2", "oak", "birch"), (0.28, 0.28, 0.28, 0.16))[0]
            H = rng.uniform(20.0, 31.0) * (1.0 + 0.15 * _smooth(300.0, 800.0, r))
            if key == "birch":
                H *= 0.85
            elif conifer:
                H *= 1.10
            sxy = rng.uniform(0.85, 1.25)
            yaw = rng.uniform(0, 2 * math.pi)
            V, F, T = tpl[key]
            V = V.copy()
            jm = (T == 1)
            V[jm] += np.array([0.035, 0.035, 0.025]) * (np.random.default_rng(int(u * 1e9)).random((int(jm.sum()), 3)) * 2 - 1)
            c, s = math.cos(yaw), math.sin(yaw)
            P = np.empty_like(V)
            P[:, 0] = (V[:, 0] * c - V[:, 1] * s) * H * sxy + x
            P[:, 1] = (V[:, 0] * s + V[:, 1] * c) * H * sxy + y
            P[:, 2] = V[:, 2] * H + z0
            pal = CONIFER_COLS if conifer else DECID_COLS
            col = np.array(rng.choice(pal)) * rng.uniform(0.62, 1.05) * np.array(
                [rng.uniform(0.9, 1.1), 1.0, rng.uniform(0.9, 1.1)])
            shade = 0.55 + 0.60 * np.clip(V[:, 2], 0.0, 1.0)
            C = np.where((T == 1)[:, None], col[None, :], np.array(TRUNK_COL)[None, :]) * shade[:, None]
            w = min(1.0, max(0.0, (r - 250.0) / 650.0)) ** 0.9 * 0.7
            C = C * (1 - w) + np.array(HAZE)[None, :] * w
            Vs.append(P)
            Fs.append(F + off)
            Cs.append(C)
            off += len(P)
        V = np.concatenate(Vs)
        F = np.concatenate(Fs)
        C = np.concatenate(Cs)
        name = f"forest_far_{SECTORS[k]}"
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(V))
        mesh.vertices.foreach_set("co", V.astype(np.float32).ravel())
        mesh.loops.add(len(F) * 3)
        mesh.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        mesh.polygons.add(len(F))
        mesh.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 3)
        mesh.polygons.foreach_set("loop_total", np.full(len(F), 3, dtype=np.int32))
        mesh.update()
        mesh.validate()
        a = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set("color", np.concatenate([C, np.ones((len(C), 1))], axis=1).astype(np.float32).ravel())
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        reg.add(obj, "forest_far", "opaque", collection=COLLECTION, trees=len(lst))
        total += len(lst)
    return total


# ---------------------------------------------------------------- far buildings
def _gable(bm, cx, cy, w, d, wall_h, roof_h, yaw, z0):
    m = Matrix.Translation((cx, cy, z0)) @ Matrix.Rotation(yaw, 4, 'Z')
    common.add_box(bm, m @ Vector((0, 0, wall_h / 2 - 3.0)), (w, d, wall_h + 6.0), 0, yaw)
    hw, hd = w / 2, d / 2
    pts = [(-hw, -hd, wall_h), (hw, -hd, wall_h), (hw, hd, wall_h), (-hw, hd, wall_h),
           (0, -hd, wall_h + roof_h), (0, hd, wall_h + roof_h)]
    vs = [bm.verts.new(m @ Vector(p)) for p in pts]
    for idx in ((0, 1, 4), (2, 3, 5), (1, 2, 5, 4), (3, 0, 4, 5)):
        bm.faces.new([vs[i] for i in idx]).material_index = 1


def _far_buildings(reg):
    wall = common.simple_material("M_far_plaster_h", (0.46, 0.46, 0.46), 0.9)
    roof = common.simple_material("M_far_roof_h", (0.20, 0.16, 0.16), 0.9)
    # farm cluster
    ang, r = math.radians(-72), 430.0
    fx, fy = r * math.cos(ang), r * math.sin(ang)
    z0 = terrain_z(fx, fy)
    bm = bmesh.new()
    _gable(bm, fx, fy, 14.0, 9.0, 5.0, 4.0, math.radians(15), z0)
    _gable(bm, fx + 18, fy - 4, 22.0, 11.0, 6.0, 5.0, math.radians(15), terrain_z(fx + 18, fy - 4))
    _gable(bm, fx - 14, fy + 12, 9.0, 8.0, 4.0, 3.0, math.radians(30), terrain_z(fx - 14, fy + 12))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    reg.add(common.obj_from_bmesh("farm_far_01", bm, [wall, roof]), "distant_building", "opaque", collection=COLLECTION)
    # church with spire
    ang, r = math.radians(-99), 600.0
    cx, cy = r * math.cos(ang), r * math.sin(ang)
    z0 = terrain_z(cx, cy)
    bm = bmesh.new()
    _gable(bm, cx, cy, 9.0, 18.0, 7.0, 5.0, math.radians(20), z0)
    tm = Matrix.Translation((cx - 7.0, cy - 6.0, z0)) @ Matrix.Rotation(math.radians(20), 4, 'Z')
    tc = tm @ Vector((0, 0, 8.0 - 3.0))
    common.add_box(bm, tc, (5.0, 5.0, 26.0), 0, math.radians(20))
    res = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=3.9, radius2=0.0, depth=17.0,
                                matrix=Matrix.Translation((tc.x, tc.y, z0 + 16.0 + 8.5))
                                @ Matrix.Rotation(math.radians(65), 4, 'Z'))
    for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    reg.add(common.obj_from_bmesh("farm_far_02", bm, [wall, roof]), "distant_building", "opaque", collection=COLLECTION)


# ---------------------------------------------------------------- build
def build(reg):
    noise.seed_set(fl.SEED)
    reg.collection(COLLECTION)
    _ring(reg)
    _add_forest(reg, _tree_material())
    _far_buildings(reg)
