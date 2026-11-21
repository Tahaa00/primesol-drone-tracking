"""Grey-box of forest_layout.py for early previews (terrain, trees, track, stand, hut, rocks, logs).

blender -b --factory-startup -P synth3d/world/forest_blockout.py -- --out runs/synth3d/world/forest_blockout [--assets DIR]
Writes top.jpg (orthographic, 1280x1280) and <camera>.jpg (1280x720) for every camera spot.
"""

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import forest_layout as F  # noqa: E402

CROWN = {  # species: (crown base as fraction of height, crown radius as fraction of height, shape)
    "beech": (0.45, 0.22, "ball"), "oak": (0.4, 0.26, "ball"), "birch": (0.5, 0.14, "ball"),
    "spruce": (0.2, 0.13, "cone"), "pine": (0.6, 0.15, "ball"),
}


def mat(name, rgb, rough=0.85):
    return common.simple_material(name, rgb, rough)


def terrain(name, x0, y0, x1, y1, step, material):
    bm = bmesh.new()
    nx, ny = int((x1 - x0) / step) + 1, int((y1 - y0) / step) + 1
    verts = [[bm.verts.new((x0 + i * step, y0 + j * step, F.ground_z(x0 + i * step, y0 + j * step)))
              for j in range(ny)] for i in range(nx)]
    for i in range(nx - 1):
        for j in range(ny - 1):
            bm.faces.new((verts[i][j], verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1]))
    return common.obj_from_bmesh(name, bm, [material])


def strip(bm, pts, width, dz, z_of):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 2))
        for k in range(n):
            ax, ay = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
            bx, by = x0 + (x1 - x0) * (k + 1) / n, y0 + (y1 - y0) * (k + 1) / n
            d = math.hypot(bx - ax, by - ay)
            ox, oy = -(by - ay) / d * width / 2, (bx - ax) / d * width / 2
            q = [(ax + ox, ay + oy), (bx + ox, by + oy), (bx - ox, by - oy), (ax - ox, ay - oy)]
            bm.faces.new([bm.verts.new((px, py, z_of(px, py) + dz)) for px, py in q])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets")
    args = ap.parse_args(common.script_args())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    common.set_assets(common.asset_root(args.assets))
    common.setup_render(scene, 1.0, 8)
    common.basic_light(scene)

    terrain("terrain", -160, -160, 160, 160, 2.5, mat("floor", (0.16, 0.12, 0.07)))
    bm = bmesh.new()
    xs = list(range(-160, 161, 4))
    for x0, x1 in zip(xs, xs[1:]):  # meadow south of the edge
        q = [(x0, -160), (x1, -160), (x1, F.edge_y(x1)), (x0, F.edge_y(x0))]
        bm.faces.new([bm.verts.new((px, py, F.ground_z(px, py) + 0.03)) for px, py in q])
    common.obj_from_bmesh("meadow", bm, [mat("meadow", (0.25, 0.4, 0.1))])
    bm = bmesh.new()
    c = F.CLEARING
    for k in range(64):
        a0, a1 = 2 * math.pi * k / 64, 2 * math.pi * (k + 1) / 64
        q = [(c["cx"], c["cy"]), (c["cx"] + c["rx"] * math.cos(a0), c["cy"] + c["ry"] * math.sin(a0)),
             (c["cx"] + c["rx"] * math.cos(a1), c["cy"] + c["ry"] * math.sin(a1))]
        bm.faces.new([bm.verts.new((px, py, F.ground_z(px, py) + 0.03)) for px, py in q])
    common.obj_from_bmesh("clearing_grass", bm, [mat("clearing", (0.3, 0.42, 0.12))])
    bm = bmesh.new()
    strip(bm, F.TRACK, F.TRACK_WIDTH, 0.05, F.ground_z)
    common.obj_from_bmesh("track", bm, [mat("track", (0.45, 0.4, 0.32))])

    leaf = {"beech": mat("beech", (0.12, 0.28, 0.05)), "oak": mat("oak", (0.1, 0.22, 0.05)),
            "birch": mat("birch", (0.25, 0.38, 0.08)), "spruce": mat("spruce", (0.04, 0.12, 0.06)),
            "pine": mat("pine", (0.08, 0.17, 0.07))}
    bark, snag_m = mat("bark", (0.18, 0.14, 0.1)), mat("snag", (0.35, 0.32, 0.28))
    order = list(leaf) + ["bark", "snag"]
    mats = [leaf[k] for k in leaf] + [bark, snag_m]
    bm = bmesh.new()
    for t in F.trees():
        h, x, y, z = t["height"], t["x"], t["y"], t["z"]
        r = 0.012 * h + 0.08
        res = bmesh.ops.create_cone(bm, segments=6, radius1=r, radius2=r * 0.4, depth=h,
                                    matrix=Matrix.Translation((x, y, z + h / 2)))
        mi = order.index("snag" if t["dead"] else "bark")
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.material_index = mi
        if t["dead"]:
            continue
        base, rad, shape = CROWN[t["species"]]
        if shape == "cone":
            res = bmesh.ops.create_cone(bm, segments=8, radius1=rad * h, radius2=0, depth=h * (1 - base),
                                        matrix=Matrix.Translation((x, y, z + h * (1 + base) / 2)))
        else:
            hc = h * (1 - base)
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0,
                                             matrix=Matrix.Translation((x, y, z + h * base + hc / 2))
                                             @ Matrix.Diagonal((rad * h, rad * h, hc / 2, 1)))
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.material_index = order.index(t["species"])
    common.obj_from_bmesh("trees", bm, mats)

    bm = bmesh.new()
    for lg in F.fallen_logs():
        res = bmesh.ops.create_cone(bm, segments=8, radius1=lg["diameter"] / 2, radius2=lg["diameter"] / 2.5,
                                    depth=lg["length"],
                                    matrix=Matrix.Translation((lg["x"], lg["y"], lg["z"] + lg["diameter"] / 2))
                                    @ Matrix.Rotation(math.radians(lg["yaw"]), 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
    common.obj_from_bmesh("logs", bm, [snag_m])
    bm = bmesh.new()
    for rk in F.rocks():
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rk["scale"] * 0.6,
                                   matrix=Matrix.Translation((rk["x"], rk["y"], rk["z"] + rk["scale"] * 0.2)))
    common.obj_from_bmesh("rocks", bm, [mat("rock", (0.38, 0.38, 0.35))])

    wood = mat("wood", (0.35, 0.25, 0.15))
    hs = F.HUNTING_STAND
    bm = bmesh.new()
    z0 = F.ground_z(hs["x"], hs["y"])
    rot = math.radians(hs["yaw"])
    for dx in (-1.1, 1.1):
        for dy in (-1.1, 1.1):
            common.add_box(bm, (hs["x"] + dx, hs["y"] + dy, z0 + hs["platform_z"] / 2), (0.15, 0.15, hs["platform_z"]))
    common.add_box(bm, (hs["x"], hs["y"], z0 + hs["platform_z"] + 1.0), hs["cabin"], rot_z=rot)
    common.add_box(bm, (hs["x"], hs["y"], z0 + hs["platform_z"] + 2.15), (2.6, 2.6, 0.12), rot_z=rot)
    common.obj_from_bmesh(hs["name"], bm, [wood])
    hut = F.HUT
    bm = bmesh.new()
    z0 = F.ground_z(hut["x"], hut["y"])
    common.add_box(bm, (hut["x"], hut["y"], z0 + hut["h"] / 2), (hut["w"], hut["d"], hut["h"]), rot_z=math.radians(hut["yaw"]))
    common.add_box(bm, (hut["x"], hut["y"], z0 + hut["h"] + 0.4), (hut["w"] + 0.6, hut["d"] + 0.6, 0.2),
                   rot_z=math.radians(hut["yaw"]))
    common.obj_from_bmesh(hut["name"], bm, [wood])

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    top = bpy.data.cameras.new("top")
    top.type = 'ORTHO'
    top.ortho_scale = 2 * F.EXTENT * 1.1
    top.clip_end = 2000
    top_obj = bpy.data.objects.new("top", top)
    top_obj.location = (0, 0, 400)
    scene.collection.objects.link(top_obj)
    markers = []
    bm = bmesh.new()
    for cdef in F.CAMERAS:
        common.add_box(bm, (cdef["x"], cdef["y"], cdef["z"] + 40), (3, 3, 2))
        d = (math.cos(math.radians(cdef["yaw"])), math.sin(math.radians(cdef["yaw"])))
        common.add_box(bm, (cdef["x"] + 8 * d[0], cdef["y"] + 8 * d[1], cdef["z"] + 40), (16, 1.0, 0.5),
                       rot_z=math.radians(cdef["yaw"]))
    markers.append(common.obj_from_bmesh("camera_markers", bm, [mat("marker", (1, 0.02, 0.02), 0.5)]))
    scene.render.resolution_x = scene.render.resolution_y = 1280
    scene.camera = top_obj
    scene.render.filepath = str(out / "top.jpg")
    bpy.ops.render.render(write_still=True)
    for m in markers:
        m.hide_render = True
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    for cdef in F.CAMERAS:
        cam = common.make_camera(cdef["name"], cdef["x"], cdef["y"], cdef["yaw"], cdef["pitch"], z=cdef["z"])
        scene.camera = cam
        scene.render.filepath = str(out / f"{cdef['name']}.jpg")
        bpy.ops.render.render(write_still=True)
    print("[forest_blockout] done", out)


if __name__ == "__main__":
    main()
