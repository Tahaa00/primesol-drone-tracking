"""Quick grey-box of layout.py (simple houses, trees, roads) for early previews.

blender -b --factory-startup -P synth3d/world/blockout.py -- --out runs/synth3d/world/blockout [--assets DIR]
Renders top.jpg (orthographic, whole layout) and <camera>.jpg for 3 camera spots at 1280x720.
"""

import argparse
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import layout as L  # noqa: E402


def mat(name, rgb, rough=0.8):
    return common.simple_material(name, rgb, rough)


def slab(name, rect, z, thick, m):
    x0, y0, x1, y1 = rect
    bm = bmesh.new()
    common.add_box(bm, ((x0 + x1) / 2, (y0 + y1) / 2, z - thick / 2), (x1 - x0, y1 - y0, thick))
    return common.obj_from_bmesh(name, bm, [m])


def house(h, wall, roof, floor_h=2.8):
    bm = bmesh.new()
    hgt = h["floors"] * floor_h
    common.add_box(bm, (h["x"], h["y"], hgt / 2), (h["w"], h["d"], hgt), 0)
    r = h.get("roof", "flat")
    if r != "flat":
        along_x = r in ("gable_x", "hip") if h["w"] >= h["d"] else r == "gable_x"
        span = h["d"] if along_x else h["w"]
        rise = span / 2 * math.tan(math.radians(40))
        hw, hd = h["w"] / 2 + 0.4, h["d"] / 2 + 0.4
        x, y = h["x"], h["y"]
        if along_x:
            verts = [(x - hw, y - hd, hgt), (x + hw, y - hd, hgt), (x + hw, y + hd, hgt), (x - hw, y + hd, hgt),
                     (x - hw + (hd if r == "hip" else 0), y, hgt + rise), (x + hw - (hd if r == "hip" else 0), y, hgt + rise)]
            faces = [(0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4)]
        else:
            verts = [(x - hw, y - hd, hgt), (x + hw, y - hd, hgt), (x + hw, y + hd, hgt), (x - hw, y + hd, hgt),
                     (x, y - hd + (hw if r == "hip" else 0), hgt + rise), (x, y + hd - (hw if r == "hip" else 0), hgt + rise)]
            faces = [(1, 2, 5, 4), (3, 0, 4, 5), (0, 1, 4), (2, 3, 5)]
        vs = [bm.verts.new(v) for v in verts]
        for f in faces:
            bm.faces.new([vs[i] for i in f]).material_index = 1
    return common.obj_from_bmesh(h["name"], bm, [wall, roof])


def line_box(bm, p0, p1, height, thick, z0=0.0):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    common.add_box(bm, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, z0 + height / 2), (length, thick, height),
                   rot_z=math.atan2(dy, dx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets")
    args = ap.parse_args(common.script_args())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    common.set_assets(common.asset_root(args.assets))
    common.setup_render(scene, 1.0, 8)
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    common.basic_light(scene)
    rnd = random.Random(L.SEED)

    slab("ground", (-600, -600, 600, 600), -0.01, 0.02, mat("g", (0.2, 0.3, 0.1)))
    slab("field", L.FIELD, 0.0, 0.01, mat("field", (0.45, 0.42, 0.18)))
    for i, r in enumerate(L.LAWNS):
        slab(f"lawn_{i}", r, 0.005, 0.01, mat("lawn", (0.15, 0.35, 0.08)))
    for n, r in L.ROADS.items():
        slab(n, r, 0.02, 0.03, mat("asphalt", (0.08, 0.08, 0.085)))
    for n, r in L.SIDEWALKS.items():
        slab(n, r, L.CURB_HEIGHT, 0.12, mat("walk", (0.45, 0.43, 0.4)))
    for i, r in enumerate(L.DRIVEWAYS):
        slab(f"drive_{i}", r, 0.025, 0.03, mat("gravel", (0.5, 0.47, 0.4)))

    walls = {"brick": mat("brick", (0.45, 0.2, 0.12)), "plaster_white": mat("pw", (0.85, 0.84, 0.8)),
             "plaster_grey": mat("pg", (0.6, 0.6, 0.6)), "plaster_ochre": mat("po", (0.8, 0.65, 0.4)),
             "plaster_salmon": mat("ps", (0.82, 0.58, 0.48))}
    roof = mat("roof", (0.35, 0.1, 0.06))
    for h in L.HOUSES:
        house(h, walls[h["wall"]], roof)
    a = dict(L.APARTMENT)
    house(a, walls[a["wall"]], roof, floor_h=3.0)
    for g in L.GARAGES + L.SHEDS:
        house(dict(g, floors=0.9, roof="flat"), mat("garage", (0.55, 0.55, 0.52)), roof)
    b = L.BUS_STOP
    house(dict(b, floors=0.9, roof="flat"), mat("busstop", (0.3, 0.35, 0.4)), roof)

    bark, leaf, fir = mat("bark", (0.15, 0.1, 0.06)), mat("leaf", (0.1, 0.25, 0.05)), mat("fir", (0.05, 0.15, 0.06))
    for t in L.TREES:
        bm = bmesh.new()
        h = t["height"]
        conifer = t["species"].startswith(("fir", "pine"))
        bmesh.ops.create_cone(bm, segments=8, radius1=0.15 * h / 10 + 0.05, radius2=0.08, depth=h * 0.5,
                              matrix=common.Matrix.Translation((t["x"], t["y"], h * 0.25)))
        if conifer:
            res = bmesh.ops.create_cone(bm, segments=10, radius1=h * 0.22, radius2=0.0, depth=h * 0.85,
                                        matrix=common.Matrix.Translation((t["x"], t["y"], h * 0.575)))
        else:
            res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=h * 0.32,
                                             matrix=common.Matrix.Translation((t["x"], t["y"], h * 0.66)))
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.material_index = 1
        common.obj_from_bmesh(t["name"], bm, [bark, fir if conifer else leaf])
    bm = bmesh.new()
    for x, y in L.BUSHES:
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.8, matrix=common.Matrix.Translation((x, y, 0.6)))
    common.obj_from_bmesh("bushes", bm, [leaf])

    bm = bmesh.new()
    for pts, height, thick in L.HEDGES:
        for p0, p1 in zip(pts, pts[1:]):
            line_box(bm, p0, p1, height, thick)
    common.obj_from_bmesh("hedges", bm, [mat("hedge", (0.06, 0.18, 0.05))])
    bm = bmesh.new()
    for pts in L.PICKET_FENCES + L.CHAINLINK_FENCES:
        for p0, p1 in zip(pts, pts[1:]):
            line_box(bm, p0, p1, 1.1, 0.05)
    common.obj_from_bmesh("fences", bm, [mat("fence", (0.8, 0.78, 0.72))])

    bm = bmesh.new()
    for line, poles in L.POWER_LINES.items():
        for x, y in poles:
            bmesh.ops.create_cone(bm, segments=8, radius1=0.13, radius2=0.1, depth=L.POLE_HEIGHT,
                                  matrix=common.Matrix.Translation((x, y, L.POLE_HEIGHT / 2)))
        for (x0, y0), (x1, y1) in zip(poles, poles[1:]):
            for off in (-0.7, 0.0, 0.7):
                ox, oy = (0, off) if line == "main" else (off, 0)
                line_box(bm, (x0 + ox, y0 + oy), (x1 + ox, y1 + oy), 0.03, 0.03, z0=L.CROSSARM_Z + 0.2)
    for lp in L.STREET_LAMPS:
        bmesh.ops.create_cone(bm, segments=6, radius1=0.07, radius2=0.05, depth=5.5,
                              matrix=common.Matrix.Translation((lp["x"], lp["y"], 2.75)))
    common.obj_from_bmesh("poles_wires_lamps", bm, [mat("metal", (0.12, 0.12, 0.12))])
    for c in L.CARS + [dict(L.COVERED_CAR, color=(0.5, 0.5, 0.45))]:
        bm = bmesh.new()
        common.add_box(bm, (c["x"], c["y"], 0.55), (4.3, 1.8, 0.8), rot_z=math.radians(c["yaw"]))
        common.add_box(bm, (c["x"], c["y"], 1.2), (2.2, 1.6, 0.55), rot_z=math.radians(c["yaw"]))
        common.obj_from_bmesh(c["name"], bm, [mat(f"car_{c['name']}", c["color"], 0.3)])

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    top = bpy.data.cameras.new("top")
    top.type = 'ORTHO'
    top.ortho_scale = 2 * L.EXTENT * 1.05
    top.clip_end = 2000
    top_obj = bpy.data.objects.new("top", top)
    top_obj.location = (0, 0, 400)
    scene.collection.objects.link(top_obj)
    scene.render.resolution_x, scene.render.resolution_y = 1280, 1280
    for c in L.CAMERAS:  # camera markers: red pins
        bm = bmesh.new()
        common.add_box(bm, (c["x"], c["y"], 1.0), (2.5, 2.5, 2.0))
        d = (math.cos(math.radians(c["yaw"])), math.sin(math.radians(c["yaw"])))
        line_box(bm, (c["x"], c["y"]), (c["x"] + 14 * d[0], c["y"] + 14 * d[1]), 0.3, 0.8, z0=1.5)
        o = common.obj_from_bmesh(f"marker_{c['name']}", bm, [mat("marker", (1, 0.02, 0.02), 0.5)])
        o.hide_render = False
    scene.camera = top_obj
    scene.render.filepath = str(out / "top.jpg")
    bpy.ops.render.render(write_still=True)
    for o in bpy.data.objects:
        if o.name.startswith("marker_"):
            o.hide_render = True
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    for c in L.CAMERAS:
        cam = common.make_camera(c["name"], c["x"], c["y"], c["yaw"], c["pitch"])
        scene.camera = cam
        scene.render.filepath = str(out / f"{c['name']}.jpg")
        bpy.ops.render.render(write_still=True)
    print("[blockout] done", out)


if __name__ == "__main__":
    main()
