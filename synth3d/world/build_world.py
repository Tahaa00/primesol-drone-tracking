"""Assemble a world (forest = default, or the older village) from its parts; write blend + manifest.

blender -b --factory-startup -P synth3d/world/build_world.py -- --out DIR
        [--world forest|village] [--assets DIR] [--preset noon] [--set key=value ...] [--parts a,b,...]

Writes DIR/world_<world>.blend and DIR/world_manifest.json.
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
import layout  # noqa: E402

WORLDS = {
    "forest": ("forest_layout", ["forest_ground", "forest_horizon", "forest_trees", "forest_structures", "cameras"]),
    "village": ("layout", ["terrain", "streets", "houses", "props", "vegetation", "cameras"]),
}

OCCLUSION_DOC = {
    "opaque": "blocks a drone completely (trunks, snags, logs, rocks, hut, hunting-stand cabin; village: walls, roofs, cars)",
    "see_through": "has real gaps: a drone behind it is partly visible (leaf crowns, bushes, ferns, saplings, stand legs; village: fences, wires)",
    "ground": "ground surfaces and far terrain; a drone below the horizon line is hidden by it",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets")
    ap.add_argument("--preset", default="noon")
    ap.add_argument("--set", nargs="*", default=[], help="environment overrides key=value")
    ap.add_argument("--world", default="forest", choices=sorted(WORLDS))
    ap.add_argument("--parts", help="comma list, default: all parts of the world")
    ap.add_argument("--samples", type=int, default=16)
    args = ap.parse_args(common.script_args())

    lay_name, parts = WORLDS[args.world]
    lay = importlib.import_module(lay_name)
    import cameras  # noqa: E402
    cameras.LAYOUT = lay
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = f"world_{args.world}"
    assets = common.set_assets(common.asset_root(args.assets))
    common.setup_render(scene, 1.0, args.samples)
    scene.view_layers[0].use_pass_object_index = True

    reg = common.Registry(scene)
    part_seconds = {}
    for name in (args.parts.split(",") if args.parts else parts):
        t = time.time()
        importlib.import_module(name).build(reg)
        part_seconds[name] = round(time.time() - t, 1)
        print(f"[build_world] {name}: {part_seconds[name]} s, objects so far {len(reg.records)}", flush=True)

    import environment  # noqa: E402
    env = environment.apply_environment(scene, args.preset, **environment.parse_set(args.set))
    presets = {}
    for name in environment.load_presets().get("presets", environment.load_presets()):
        if name == "defaults":
            continue
        presets[name] = environment.resolve(name)

    objects = reg.manifest_objects()
    tris_drawn, tris_unique = common.scene_triangles(scene)
    by_type, by_occ = {}, {}
    for rec in objects.values():
        by_type[rec["type"]] = by_type.get(rec["type"], 0) + 1
        by_occ[rec["occlusion"]] = by_occ.get(rec["occlusion"], 0) + 1

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    blend = out / f"world_{args.world}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    build_s = round(time.time() - t0, 1)

    manifest = {
        "version": 1, "world": args.world, "units": "m", "up": "+Z",
        "yaw_convention": "deg, 0=+X east, CCW positive; pitch deg, positive up",
        "extent_xy": [[-lay.EXTENT, -lay.EXTENT], [lay.EXTENT, lay.EXTENT]],
        "blend": blend.name, "assets_root": str(assets),
        "seed": lay.SEED, "build_seconds": build_s, "part_seconds": part_seconds,
        "triangles_total": tris_drawn, "triangles_unique_meshes": tris_unique,
        "environment_applied": env,
        "lighting_presets": presets,
        "occlusion_classes": OCCLUSION_DOC,
        "id_pass": "object pass_index == objects[name].id, 0 = sky / background",
        "objects": objects,
        "cameras": cameras.camera_manifest(reg),
        "stats": {"objects": len(objects), "by_type": by_type, "by_occlusion": by_occ},
    }
    (out / "world_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[build_world] done in {build_s} s: {len(objects)} objects, tris drawn {tris_drawn:,}, "
          f"unique {tris_unique:,}, by_type {by_type}", flush=True)


if __name__ == "__main__":
    main()
