"""Forest world part: German hunting stand (Hochsitz/Kanzel) and woodcutter hut.

Opaque man-made occluders that fully hide a drone. Everything is built from
boxes/cylinders in world coordinates on top of ``forest_layout.ground_z``.
Local frame of each structure: +X = facing direction (yaw), +Y = left, Z up.
"""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

import common
import forest_layout as fl

COLLECTION = "Structures"


# ---------------------------------------------------------------- materials
def _bark_material():
    key = ("struct", "bark")
    if key in common._MAT_CACHE:
        return common._MAT_CACHE[key]
    folder = common.ASSETS / "ph_texture_bark_brown_02"
    mat = bpy.data.materials.new("M_struct_bark")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / 0.7,) * 3
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    for fname, sock, nc in (("bark_brown_02_diff_1k.jpg", "Base Color", False),
                            ("bark_brown_02_rough_1k.jpg", "Roughness", True)):
        t = common._tex(nt.nodes, folder / fname, nc)
        nt.links.new(mapping.outputs["Vector"], t.inputs["Vector"])
        nt.links.new(t.outputs["Color"], bsdf.inputs[sock])
    n = common._tex(nt.nodes, folder / "bark_brown_02_nor_gl_1k.jpg", True)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(mapping.outputs["Vector"], n.inputs["Vector"])
    nt.links.new(n.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    common._MAT_CACHE[key] = mat
    return mat


def _plank_material(horizontal=False):
    """Weathered grey-brown boards: procedural vertical grain (stretched noise), no image needed."""
    key = ("struct", "plank_h" if horizontal else "plank")
    if key in common._MAT_CACHE:
        return common._MAT_CACHE[key]
    mat = bpy.data.materials.new("M_struct_plank_h" if horizontal else "M_struct_plank")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.2, 22.0, 22.0) if horizontal else (22.0, 22.0, 2.2)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.085, 0.05, 0.03, 1)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (0.20, 0.135, 0.085, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    common._MAT_CACHE[key] = mat
    return mat


def _mats():
    S = common.simple_material
    return dict(
        plank=_plank_material(),
        plank_h=_plank_material(True),
        bark=_bark_material(),
        felt=S("M_struct_felt", (0.06, 0.06, 0.065), 0.9),
        dark=S("M_struct_dark", (0.012, 0.012, 0.014), 0.9),
        door=S("M_struct_door", (0.22, 0.14, 0.08), 0.8),
        stone=S("M_struct_stone", (0.30, 0.29, 0.27), 0.95),
        grain=S("M_struct_endgrain", (0.62, 0.48, 0.30), 0.8),
        tin=S("M_struct_tin", (0.20, 0.21, 0.22), 0.6),
        tin_rib=S("M_struct_tin_rib", (0.26, 0.27, 0.28), 0.55),
    )


# ---------------------------------------------------------------- geometry helpers
class Frame:
    """local (x forward, y left, z up) -> world, origin at (x, y, z0)."""

    def __init__(self, x, y, z0, yaw_deg):
        self.m = Matrix.Translation((x, y, z0)) @ Matrix.Rotation(math.radians(yaw_deg), 4, 'Z')
        self.yaw = math.radians(yaw_deg)

    def w(self, p):
        return self.m @ Vector(p)

    def xy_ground(self, lx, ly):
        p = self.w((lx, ly, 0))
        return fl.ground_z(p.x, p.y)


def box(bm, F, c, size, mi=0, rot=None):
    mat = F.m @ Matrix.Translation(c) @ (rot if rot is not None else Matrix.Identity(4)) @ Matrix.Diagonal((*size, 1))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index = mi
    return res


def cyl(bm, F, p0, p1, r, mi=0, seg=8, cap_mi=None):
    a, b = F.w(p0), F.w(p1)
    d = b - a
    ln = d.length
    mat = Matrix.Translation((a + b) / 2) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=r,
                                depth=ln, matrix=mat)
    dn = d.normalized()
    for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index = mi
        if cap_mi is not None and abs(f.normal.dot(dn)) > 0.9:
            f.material_index = cap_mi
    return res


def rot_y(deg):
    return Matrix.Rotation(math.radians(deg), 4, 'Y')


def rot_x(deg):
    return Matrix.Rotation(math.radians(deg), 4, 'X')


def boards(bm, F, x0, x1, y0, y1, z0, z1, axis, width=0.14, thick=0.04, mi=0, rng=None, cuts=(), top_fn=None):
    """Vertical boards filling a wall plane. axis 'x': wall runs along X at y=y0 (thickness along Y);
    axis 'y': wall runs along Y at x=x0. cuts: (a0, a1, z_lo, z_hi) openings along the run axis."""
    rng = rng or random.Random(1)
    run0, run1 = (x0, x1) if axis == 'x' else (y0, y1)
    n = max(1, int(round((run1 - run0) / width)))
    w = (run1 - run0) / n
    for i in range(n):
        a = run0 + i * w
        b = a + w
        c = (a + b) / 2
        off = 0.012 * (i % 2)
        zt = z1 if top_fn is None else top_fn(c)
        spans = [(z0, zt)]
        for (c0, c1, zl, zh) in cuts:
            if b > c0 + 1e-6 and a < c1 - 1e-6:
                new = []
                for (s0, s1) in spans:
                    if zl > s0:
                        new.append((s0, min(zl, s1)))
                    if zh < s1:
                        new.append((max(zh, s0), s1))
                spans = new
        for (s0, s1) in spans:
            if s1 - s0 < 0.02:
                continue
            h = s1 - s0
            zc = (s0 + s1) / 2
            if axis == 'x':
                box(bm, F, (c, y0 + off, zc), (w - 0.006, thick, h), mi)
            else:
                box(bm, F, (x0 + off, c, zc), (thick, w - 0.006, h), mi)


def _obj(name, bm, mats, mi_list):
    return common.obj_from_bmesh(name, bm, [mats[k] for k in mi_list])


# ---------------------------------------------------------------- hunting stand
def build_stand(reg, M):
    cfg = fl.HUNTING_STAND
    gz = fl.ground_z(cfg["x"], cfg["y"])
    F = Frame(cfg["x"], cfg["y"], gz, cfg["yaw"])
    H = cfg["platform_z"]                  # platform top above local ground
    # materials: 0 plank, 1 felt, 2 dark, 3 door, 4 bark
    cab = bmesh.new()
    leg = bmesh.new()

    # ---- legs (round logs d 0.18), splayed: bottom on ground, top under platform
    top_h = H - 0.18
    legs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            tx, ty = sx * 1.05 - 0.15, sy * 1.0
            bx, by = sx * 1.45 - 0.15, sy * 1.4
            bz = F.xy_ground(bx, by) - 0.15
            legs.append(((bx, by, bz), (tx, ty, top_h)))
            cyl(leg, F, (bx, by, bz), (tx, ty, top_h + 0.05), 0.09, mi=4, seg=8)

    def at(i, t):
        (b, tp) = legs[i]
        return tuple(b[k] + (tp[k] - b[k]) * t for k in range(3))

    # leg index: 0 (-,-) 1 (-,+) 2 (+,-) 3 (+,+). Sides as pairs.
    for (a, b) in ((0, 1), (2, 3), (0, 2), (1, 3)):
        cyl(leg, F, at(a, 0.45), at(b, 0.45), 0.045, mi=4, seg=6)          # horizontal brace
        cyl(leg, F, at(a, 0.10), at(b, 0.62), 0.04, mi=4, seg=6)           # diagonal braces (X)
        cyl(leg, F, at(b, 0.10), at(a, 0.62), 0.04, mi=4, seg=6)
    cyl(leg, F, at(0, 0.82), at(1, 0.82), 0.05, mi=4, seg=6)
    cyl(leg, F, at(2, 0.82), at(3, 0.82), 0.05, mi=4, seg=6)

    # ---- platform frame + floor (in cabin object, opaque)
    px0, px1, py = -1.35, 1.6, 1.25
    for yy in (-1, 1):
        cyl(cab, F, (px0, yy * 1.0, H - 0.14), (px1, yy * 1.0, H - 0.14), 0.075, mi=4, seg=6)
    for xx in (-1.2, -0.2, 0.8, 1.45):
        box(cab, F, (xx, 0, H - 0.14), (0.12, 2.3, 0.12), 5)
    nfl = int(round((px1 - px0) / 0.15))
    fw = (px1 - px0) / nfl
    for i in range(nfl):
        box(cab, F, (px0 + (i + 0.5) * fw, 0, H - 0.035), (fw - 0.01, 2 * py, 0.05), 5)

    # ---- cabin 2 x 2 x 2 : x -1.2..0.8, y -1..1, z H..H+2
    cx0, cx1, cy0, cy1 = -1.2, 0.8, -1.0, 1.0
    z0, z1 = H, H + 2.0
    boards(cab, F, cx0, cx1, cy0, cy0, z0, z1, 'x', mi=0)                  # right (-y) wall
    boards(cab, F, cx0, cx1, cy1, cy1, z0, z1, 'x', mi=0)                  # left (+y) wall
    boards(cab, F, cx0, cx0, cy0, cy1, z0, z1, 'y', mi=0)                  # back wall
    slot = (-0.85, 0.2, H + 1.05, H + 1.45)                                # wide horizontal viewing slot
    door = (0.35, 0.95, H, H + 1.75)
    cuts = [(slot[0], slot[1], slot[2], slot[3]), (door[0], door[1], door[2], door[3])]
    boards(cab, F, cx1, cx1, cy0, cy1, z0, z1, 'y', mi=0, cuts=cuts)       # front wall facing the clearing
    # slot frame + door leaf + dark interior seen through the slot
    box(cab, F, (cx1 + 0.02, (slot[0] + slot[1]) / 2, slot[3] + 0.03), (0.07, slot[1] - slot[0] + 0.1, 0.05), 3)
    box(cab, F, (cx1 + 0.02, (slot[0] + slot[1]) / 2, slot[2] - 0.03), (0.07, slot[1] - slot[0] + 0.1, 0.05), 3)
    box(cab, F, (cx1 + 0.02, (door[0] + door[1]) / 2, (door[2] + door[3]) / 2 + 0.0), (0.045, door[1] - door[0] - 0.02,
                                                                                         door[3] - door[2] - 0.02), 3)
    box(cab, F, (cx1 - 0.35, 0, H + 1.0), (0.04, 1.85, 1.9), 2)
    box(cab, F, (cx1 - 0.15, (slot[0] + slot[1]) / 2, H + 1.25), (0.02, slot[1] - slot[0] - 0.02, 0.38), 2)
    box(cab, F, (0, 0, z0 + 0.02), (1.95, 1.95, 0.02), 2)
    # corner posts
    for (xx, yy) in ((cx0, cy0), (cx0, cy1), (cx1, cy0), (cx1, cy1)):
        box(cab, F, (xx, yy, (z0 + z1) / 2), (0.09, 0.09, 2.0), 3)
    # ---- shed roof (front high), rafters, felt, overhang
    ang = 9.0
    rc = (-0.2, 0, H + 2.13)
    box(cab, F, rc, (2.9, 2.6, 0.07), 1, rot=rot_y(-ang))
    for yy in (-1.1, -0.55, 0.0, 0.55, 1.1):
        box(cab, F, (rc[0], yy, rc[2] - 0.07), (2.7, 0.08, 0.1), 5, rot=rot_y(-ang))
    box(cab, F, (cx1 + 0.55, 0, H + 2.28), (0.06, 2.66, 0.1), 3)            # drip edge board
    for yy in (-1.3, 1.3):
        box(cab, F, (rc[0], yy, rc[2] + 0.02), (2.9, 0.05, 0.07), 3, rot=rot_y(-ang))

    # ---- porch railing and ladder (legs object, see-through)
    for yy in (-1.22, 1.22):
        for xx in (0.85, 1.58):
            cyl(leg, F, (xx, yy, H), (xx, yy, H + 0.95), 0.035, mi=4, seg=6)
        cyl(leg, F, (0.85, yy, H + 0.92), (1.58, yy, H + 0.92), 0.03, mi=4, seg=6)
        cyl(leg, F, (0.85, yy, H + 0.5), (1.58, yy, H + 0.5), 0.03, mi=4, seg=6)
    for yy in (-0.28, 0.28):
        gb = F.xy_ground(2.4, yy) - 0.1
        cyl(leg, F, (2.4, yy, gb), (1.55, yy, H + 0.9), 0.04, mi=4, seg=6)
    n_r = int((H + 0.5) / 0.3)
    for i in range(1, n_r):
        t = i / n_r * 0.97
        zb = F.xy_ground(2.4, 0) - 0.1
        z = zb + t * (H + 0.9 - zb)
        xr = 2.4 + (1.55 - 2.4) * t
        cyl(leg, F, (xr, -0.28, z), (xr, 0.28, z), 0.025, mi=4, seg=6)

    ob = _obj(cfg["name"], cab, M, ["plank", "felt", "dark", "door", "bark", "plank_h"])
    ob.location = (0, 0, 0)
    reg.add(ob, "hunting_stand", "opaque", source="procedural", collection=COLLECTION)
    ol = _obj(cfg["name"] + "_legs", leg, M, ["plank", "felt", "dark", "door", "bark", "plank_h"])
    reg.add(ol, "hunting_stand_legs", "see_through", source="procedural", collection=COLLECTION)


# ---------------------------------------------------------------- hut
def build_hut(reg, M):
    cfg = fl.HUT
    w, d, hh = cfg["w"], cfg["d"], cfg["h"]
    F0 = Frame(cfg["x"], cfg["y"], 0.0, cfg["yaw"])
    pts = [(sx * w / 2, sy * d / 2) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
    gs = [F0.xy_ground(*p) for p in pts]
    gmin, gmax = min(gs), max(gs)
    zf = gmax + 0.22                                   # floor / wall base height (world)
    F = Frame(cfg["x"], cfg["y"], zf, cfg["yaw"])      # local z = 0 at wall base
    # materials: 0 plank, 1 felt, 2 dark, 3 door, 4 bark, 5 stone, 6 grain, 7 tin, 8 tin_rib
    hut = bmesh.new()
    wx, wy = w / 2, d / 2
    # stone plinth: continuous course along each wall, reaching down to the lowest ground on that side
    def course(a, b, ly0, ly1, axis):
        pa = [F0.xy_ground(a, ly0), F0.xy_ground((a + b) / 2, (ly0 + ly1) / 2), F0.xy_ground(b, ly1)]
        lo = min(pa) - 0.2 - zf
        hi = 0.03
        if axis == 'x':
            box(hut, F, ((a + b) / 2, ly0, (lo + hi) / 2), (b - a + 0.2, 0.3, hi - lo), 5)
        else:
            box(hut, F, (ly0, (a + b) / 2, (lo + hi) / 2), (0.3, b - a + 0.2, hi - lo), 5)
    course(-wx, wx, -wy, -wy, 'x')
    course(-wx, wx, wy, wy, 'x')
    course(-wy, wy, -wx, -wx, 'y')
    course(-wy, wy, wx, wx, 'y')
    # corner stones, a bit proud, for a hand-laid look
    for (sx, sy) in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        lo = F0.xy_ground(sx * wx, sy * wy) - 0.25 - zf
        box(hut, F, (sx * (wx + 0.03), sy * (wy + 0.03), (lo + 0.1) / 2), (0.42, 0.42, 0.1 - lo), 5)
    # floor slab (hides the inside of the cabin base)
    box(hut, F, (0, 0, 0.1), (w - 0.1, d - 0.1, 0.1), 0)

    # walls (vertical boards). Door + small dark window on the -Y wall (faces the track).
    door = (-1.2, -0.3, 0.0, 1.9)
    win = (0.55, 1.15, 1.15, 1.7)
    boards(hut, F, -wx, wx, -wy, -wy, 0.0, hh, 'x', width=0.16, thick=0.05, mi=0, rng=random.Random(4),
           cuts=[door, win])
    boards(hut, F, -wx, wx, wy, wy, 0.0, hh, 'x', width=0.16, thick=0.05, mi=0, rng=random.Random(5))
    ridge_h = 1.0

    def gable_top(y):
        return hh + ridge_h * (1 - min(1.0, abs(y) / wy))

    for sx in (-1, 1):
        boards(hut, F, sx * wx, sx * wx, -wy, wy, 0.0, hh, 'y', width=0.16, thick=0.05, mi=0,
               top_fn=gable_top)
    # door leaf, frame, window recess
    dm = (door[0] + door[1]) / 2
    box(hut, F, (dm, -wy - 0.005, 0.95), (door[1] - door[0] - 0.04, 0.05, 1.86), 3)
    box(hut, F, (dm, -wy - 0.04, 0.5), (door[1] - door[0] - 0.14, 0.03, 0.09), 0)  # horizontal Z-brace
    box(hut, F, (dm, -wy - 0.04, 1.4), (door[1] - door[0] - 0.14, 0.03, 0.09), 0)
    box(hut, F, (door[1] - 0.12, -wy - 0.06, 0.95), (0.05, 0.05, 0.05), 2)           # handle
    for yy in (door[0] - 0.04, door[1] + 0.04):
        box(hut, F, (yy, -wy - 0.01, 0.97), (0.08, 0.07, 1.94), 3)
    box(hut, F, ((door[0] + door[1]) / 2, -wy - 0.01, 1.93), (door[1] - door[0] + 0.2, 0.07, 0.08), 3)
    wmid = (win[0] + win[1]) / 2
    box(hut, F, (wmid, -wy + 0.03, (win[2] + win[3]) / 2), (win[1] - win[0] + 0.02, 0.05, win[3] - win[2] + 0.02), 2)
    for (ax, az, sx_, sz_) in ((win[0] - 0.03, (win[2] + win[3]) / 2, 0.06, win[3] - win[2] + 0.12),
                               (win[1] + 0.03, (win[2] + win[3]) / 2, 0.06, win[3] - win[2] + 0.12),
                               (wmid, win[2] - 0.03, win[1] - win[0] + 0.12, 0.06),
                               (wmid, win[3] + 0.03, win[1] - win[0] + 0.12, 0.06)):
        box(hut, F, (ax, -wy - 0.015, az), (sx_, 0.075, sz_), 3)
    # dark interior block visible through the window
    box(hut, F, (0, 0, 1.0), (w - 0.2, d - 0.2, 1.9), 2)
    box(hut, F, (0, 0, 0.0), (w - 0.1, d - 0.1, 0.06), 2)

    # ---- gable roof, corrugated tin: eaves 0.4 on the long sides, 0.3 on the gables
    s = ridge_h / wy
    ov = 0.4
    ey, ez = wy + ov, hh - ov * s
    length = math.hypot(ey, ridge_h + ov * s)
    ang = math.degrees(math.atan2(ridge_h + ov * s, ey))
    rl = w + 0.6
    for sy in (-1, 1):
        rot = rot_x(ang if sy < 0 else -ang)
        cen = (0, sy * ey / 2, (ez + hh + ridge_h) / 2 + 0.05)
        box(hut, F, cen, (rl, length, 0.05), 7, rot=rot)
        # corrugation ribs run down the slope
        nrib = int(rl / 0.16)
        for i in range(nrib):
            xr = -rl / 2 + (i + 0.5) * rl / nrib
            c2 = Vector(cen) + Vector((xr - cen[0], 0, 0)) + (rot.to_3x3() @ Vector((0, 0, 0.035)))
            box(hut, F, tuple(c2), (0.07, length, 0.03), 8, rot=rot)
        # rafters under the eave
        for xr in (-1.7, -0.6, 0.6, 1.7):
            box(hut, F, (xr, sy * ey * 0.46, (ez + hh + ridge_h) / 2 - 0.05 - 0.04), (0.08, length * 0.95, 0.1), 0, rot=rot)
    box(hut, F, (0, 0, hh + ridge_h + 0.14), (rl + 0.02, 0.28, 0.06), 8)            # ridge cap
    for sy in (-1, 1):
        for sx in (-1, 1):
            pass
    # eave fascia boards on the gables
    for sx in (-1, 1):
        for sy in (-1, 1):
            rot = rot_x(ang if sy < 0 else -ang)
            box(hut, F, (sx * (rl / 2 - 0.03), sy * ey / 2, (ez + hh + ridge_h) / 2 + 0.02), (0.05, length, 0.12), 3, rot=rot)

    ho = _obj(cfg["name"], hut, M, ["plank", "felt", "dark", "door", "bark", "stone", "grain", "tin", "tin_rib"])
    reg.add(ho, "hut", "opaque", source="procedural", collection=COLLECTION)

    # ---- woodpile on the +Y long wall (axis of the logs along local Y)
    pile = bmesh.new()
    rng = random.Random(9)
    py_c = wy + 0.12 + 0.5
    pxs = [F0.xy_ground(x, py_c + dy) for x in (-1.25, 0, 1.25) for dy in (-0.5, 0.5)]
    base = min(pxs) - 0.05                              # world z of pile bottom
    Fp = Frame(cfg["x"], cfg["y"], base, cfg["yaw"])
    for sy in (-0.3, 0.3):   # two sleepers under the pile
        cyl(pile, Fp, (-1.3, py_c + sy, 0.05), (1.3, py_c + sy, 0.05), 0.05, mi=0, seg=6, cap_mi=1)
    rows = 6
    z = 0.12
    for r in range(rows):
        rad_base = 0.105
        x = -1.25 + (0.1 if r % 2 else 0.0) + 0.0
        while x < 1.25 - 0.02:
            rad = rad_base * rng.uniform(0.82, 1.0)
            zz = z + rad + rng.uniform(0, 0.015)
            ln = 0.95 + rng.uniform(-0.04, 0.04)
            xo = x + rad
            if xo + rad > 1.27:
                break
            cyl(pile, Fp, (xo, py_c - ln / 2, zz), (xo, py_c + ln / 2, zz), rad, mi=0, seg=7, cap_mi=1)
            x += 2 * rad + 0.004
        z += 0.2
    wp = common.obj_from_bmesh(cfg["name"] + "_woodpile", pile, [M["bark"], M["grain"]])
    reg.add(wp, "woodpile", "opaque", source="procedural", collection=COLLECTION)

    # ---- chopping block next to the door
    blk = bmesh.new()
    bx, by = -0.4, -wy - 1.3
    bz = F0.xy_ground(bx, by) - 0.05
    Fb = Frame(cfg["x"], cfg["y"], bz, cfg["yaw"])
    cyl(blk, Fb, (bx, by, 0), (bx, by, 0.5), 0.23, mi=0, seg=12, cap_mi=1)
    # axe stuck in the block: handle + head
    cyl(blk, Fb, (bx + 0.05, by, 0.52), (bx + 0.45, by, 0.95), 0.018, mi=1, seg=5)
    box(blk, Fb, (bx + 0.03, by, 0.56), (0.18, 0.025, 0.12), 2)
    cb = common.obj_from_bmesh(cfg["name"] + "_chopping_block", blk, [M["bark"], M["grain"], M["dark"]])
    reg.add(cb, "chopping_block", "opaque", source="procedural", collection=COLLECTION)


# ---------------------------------------------------------------- entry points
def build(reg):
    reg.collection(COLLECTION)
    M = _mats()
    build_stand(reg, M)
    build_hut(reg, M)


def _cam(name, x, y, yaw, pitch):
    return dict(name=name, x=x, y=y, yaw=yaw, pitch=pitch, z=round(fl.ground_z(x, y) + fl.EYE_HEIGHT, 3))


def _stand_cam(name, dist, ang_off_deg, pitch):
    c = fl.HUNTING_STAND
    a = math.radians(c["yaw"] + ang_off_deg)
    x, y = c["x"] + dist * math.cos(a), c["y"] + dist * math.sin(a)
    return _cam(name, x, y, c["yaw"] + ang_off_deg + 180.0, pitch)


_h = fl.HUT
_ha = math.radians(_h["yaw"] - 90.0)       # door side (-Y local)
PREVIEW_CAMERAS = [
    next(c for c in fl.CAMERAS if c["name"] == "cam_hunting_stand"),
    _stand_cam("stand_close_front", 8.0, 0.0, 24),
    _stand_cam("stand_close_side", 7.0, -50.0, 24),
    _cam("hut_close", _h["x"] + 10 * math.cos(_ha), _h["y"] + 10 * math.sin(_ha), _h["yaw"] - 90.0 + 180.0, 6),
    _cam("hut_close_back", _h["x"] + 8 * math.cos(math.radians(_h["yaw"] + 70)),
         _h["y"] + 8 * math.sin(math.radians(_h["yaw"] + 70)), _h["yaw"] + 70 + 180.0, 6),
]
