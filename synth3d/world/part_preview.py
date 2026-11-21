"""Build ONE world part in an empty scene and render its preview cameras.

blender -b --factory-startup -P synth3d/world/part_preview.py -- --part houses
        --out runs/synth3d/world/parts [--assets DIR] [--res-scale 0.5] [--samples 8]

The part module must define build(reg) and PREVIEW_CAMERAS (list of dicts with
name, x, y, yaw, pitch and optional z). Writes <out>/<part>_<camera>.jpg,
<out>/<part>_objects.json and prints a one-line summary.
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--part", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--assets")
ap.add_argument("--res-scale", type=float, default=0.5)
ap.add_argument("--samples", type=int, default=8)
ap.add_argument("--no-ground", action="store_true")
args = ap.parse_args(common.script_args())

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
common.set_assets(common.asset_root(args.assets))
common.setup_render(scene, args.res_scale, args.samples)
common.basic_light(scene)
if not args.no_ground and args.part not in ("streets", "terrain"):
    bpy.ops.mesh.primitive_plane_add(size=600)
    plane = bpy.context.active_object
    plane.name = "test_ground"
    plane.data.materials.append(common.simple_material("M_test_ground", (0.18, 0.22, 0.12), 0.95))

mod = importlib.import_module(args.part)
reg = common.Registry(scene)
t0 = time.time()
mod.build(reg)
build_s = time.time() - t0
tris, unique = common.scene_triangles(scene)

out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
render_s = []
for cam in mod.PREVIEW_CAMERAS:
    obj = common.make_camera(f"preview_{cam['name']}", cam["x"], cam["y"], cam["yaw"], cam["pitch"], cam.get("z"))
    scene.camera = obj
    scene.render.filepath = str(out / f"{args.part}_{cam['name']}.jpg")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    render_s.append(round(time.time() - t1, 2))

objs = reg.manifest_objects()
(out / f"{args.part}_objects.json").write_text(json.dumps(objs, indent=1))
by_type = {}
for rec in objs.values():
    by_type[rec["type"]] = by_type.get(rec["type"], 0) + 1
print(f"PART {args.part}: objects={len(objs)} by_type={by_type} build_s={build_s:.1f} "
      f"tris_drawn={tris} tris_unique={unique} render_s={render_s}")
