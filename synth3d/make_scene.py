"""Render preset clips or a directed shot job inside Blender."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil
import sys
import subprocess
from time import perf_counter, time
from uuid import uuid4

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth3d.build_base_scene import build
from synth3d.drone_model import sized_drone
from synth3d.environment import apply_environment
from synth3d.labels import visibility_summary
from synth3d.make_strip import contact_sheet, encode_video, make_previews
from synth3d.masks import fixed_threads, workbench
from synth3d.preset import DEFAULT_PRESET, load_preset, sample_preset
from synth3d.preset_paths import preset_shot
from synth3d.shot import SCENE_DIR, assets_root, checked_name, plan_shot
from synth3d.shot_render import (ShotMaskRenderer, hold_until_start, paint, placed_obstacles, shot_camera,
                                 stub_report, toggle_occluders, traffic_meshes)


class Airframes:
    def __init__(self, scene, assets):
        self.scene, self.assets = scene, assets
        self.cache = {}

    def make(self, model, seed, wingspan, *, clone=False):
        paths = {"x500": "px4_x500_base/meshes/NXP-HGD-CF.dae",
                 "cf2": "cf2_gym_pybullet_drones/cf2.dae"}
        imported = model in paths and self.assets and (self.assets / paths[model]).is_file()
        used_model = ({"x500": "mavic", "cf2": "fpv"}.get(model, model)
                      if not imported else model)
        if not (clone or imported):
            root, span = sized_drone(used_model, seed, wingspan, self.assets)
            return root, span, used_model
        key = (used_model, None if imported else seed)
        if key not in self.cache:
            template, span = sized_drone(used_model, seed, 1, self.assets)
            parts = list(template.children)
            for obj in [template, *parts]:
                for collection in list(obj.users_collection):
                    collection.objects.unlink(obj)
            self.cache[key] = (template, parts, span)
        template, parts, span = self.cache[key]
        root = template.copy()
        self.scene.collection.objects.link(root)
        root.scale = (wingspan,) * 3
        for part in parts:
            instance = part.copy()
            self.scene.collection.objects.link(instance)
            instance.parent = root
        return root, span, used_model


def _animate(root, positions):
    yaw = 0
    for frame, position in enumerate(positions):
        before = positions[max(0, frame - 1)]
        after = positions[min(len(positions) - 1, frame + 1)]
        dx, dy = after[0] - before[0], after[1] - before[1]
        if math.hypot(dx, dy) > 1e-5:
            next_yaw = math.atan2(-dx, dy)
            yaw += math.remainder(next_yaw - yaw, math.tau)
        root.location = position
        root.rotation_euler = (.12, 0, yaw)
        root.keyframe_insert(data_path="location", frame=frame)
        root.keyframe_insert(data_path="rotation_euler", frame=frame)


def _configure(scene, clip):
    scene.frame_start, scene.frame_end = 1, clip["n_frames"]
    render = scene.render
    render.resolution_x, render.resolution_y = clip["width"], clip["height"]
    render.resolution_percentage = 100
    render.fps = clip["fps"]
    render.fps_base = 1
    scene.view_settings.exposure = clip["env"].get("exposure", 0) + clip["hazards"]["exposure"]
    render.use_motion_blur = not clip["preview"] and clip["hazards"]["motion_blur"]
    render.motion_blur_shutter = clip["hazards"]["shutter"] / max(1, clip["sample_step_s"] * clip["fps"])
    render.motion_blur_position = 'CENTER'
    fixed_threads(scene)
    if clip["preview"]:
        workbench(scene)
        scene.view_settings.view_transform = 'Standard'
    else:
        scene.view_settings.view_transform = 'AgX'
        if clip["engine"] == "CYCLES":
            scene.render.engine = 'CYCLES'
            scene.cycles.samples = clip["samples"]
            scene.cycles.seed = clip["seed"] % 2**31
        else:
            scene.render.engine = 'BLENDER_EEVEE'
            scene.eevee.taa_render_samples = clip["samples"]
            scene.eevee.use_raytracing = False
    render.image_settings.file_format = 'JPEG'
    render.image_settings.color_mode = 'RGB'
    render.image_settings.quality = 94


def _remove_stale(folder, pattern, keep):
    for path in folder.iterdir():
        if path.is_file() and path.name not in keep and re.fullmatch(pattern, path.name):
            path.unlink()


def _write_yolo(yolo, name, frames, boxes, width, height):
    images, labels = yolo / "images", yolo / "labels"
    stems = set()
    for frame in range(1, len(boxes) + 1, 5):
        stem = f"{name}_{frame:05d}"
        stems.add(stem)
        shutil.copyfile(frames / f"{frame:06d}.jpg", images / f"{stem}.jpg")
        (labels / f"{stem}.txt").write_text(
            "".join(f"{box.yolo(width, height)}\n" for box in boxes[frame]), encoding="utf-8")
    for folder, suffix in ((images, ".jpg"), (labels, ".txt")):
        _remove_stale(folder, rf"{re.escape(name)}_\d{{5,}}{re.escape(suffix)}",
                      {stem + suffix for stem in stems})


def _prune(roots):
    for root in roots:
        for part in reversed(root.children_recursive):
            geometry = part.data if part.type == 'MESH' else None
            bpy.data.objects.remove(part, do_unlink=True)
            if geometry and not geometry.users:
                bpy.data.meshes.remove(geometry)
        bpy.data.objects.remove(root, do_unlink=True)


def _render_rgb(scene, frames, count):
    """Keep Blender's RGB render context warm while writing the clip."""
    seconds = []
    started = perf_counter()

    def saved(*_):
        nonlocal started
        now = perf_counter()
        seconds.append(now - started)
        started = now

    scene.render.filepath = str(frames / "######")
    bpy.app.handlers.render_write.append(saved)
    try:
        bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        bpy.app.handlers.render_write.remove(saved)
    if len(seconds) != count or not (frames / f"{count:06d}.jpg").is_file():
        raise RuntimeError(f"Expected {count} RGB frames, Blender wrote {len(seconds)}")
    return seconds


def _noise(ffmpeg, frames, count, amount, seed):
    # Process the JPEG sequence once so labels and videos see the same noisy RGB.
    pattern = "_noise_%06d.jpg"
    try:
        subprocess.run([ffmpeg, "-v", "error", "-y", "-filter_threads", "1", "-threads", "1",
                        "-start_number", "1", "-i", str(frames / "%06d.jpg"), "-vf",
                        f"noise=all_strength={max(1, round(100 * amount))}:all_seed={seed % 32768}:all_flags=t+u",
                        "-frames:v", str(count), "-q:v", "2", "-start_number", "1", str(frames / pattern)],
                       check=True, timeout=60)
        for frame in range(1, count + 1):
            (frames / (pattern % frame)).replace(frames / f"{frame:06d}.jpg")
    finally:
        for item in frames.glob("_noise_*.jpg"):
            item.unlink()


def render_clip(out, clip, scene, masks, airframes, ffmpeg, startup_s, build_s):
    start = perf_counter()
    width, height, count = clip["width"], clip["height"], clip["n_frames"]
    _configure(scene, clip)
    original_camera, camera = shot_camera(scene, clip)
    original_occluders, missing = toggle_occluders(scene, clip["occluder_toggles"])
    if missing:
        print(f"stub: no mesh for manifest IDs {', '.join(missing)}", flush=True)
    extras = placed_obstacles(scene, clip["obstacles"]["extra"])
    drones, report, paints = {}, [], []
    for item in clip["drones"]:
        track_id, model = item["id"], item["model"]
        root, span, used_model = airframes.make(
            model, item["appearance_seed"], item["wingspan_m"], clone=clip["look"] == "same"
        )
        root.name = f"Track {track_id}"
        _animate(root, item["positions"])
        hold_until_start(root, item["first_frame"])
        paints.extend(paint(root, item["colour"]))
        drones[track_id] = root
        report.append({key: value for key, value in item.items() if key != "positions"}
                      | {"rendered_model": used_model, "source_wingspan_m": span})
    traffic = {}
    for track in clip["distractor_tracks"]:
        root = traffic_meshes(scene, track, clip)
        _animate(root, track["positions"])
        traffic[track["id"]] = root
    scene.frame_set(1)
    bpy.context.view_layer.update()
    masks.capture_post_fx = clip["camera_settings"]["rolling_shutter"]
    masks.start_clip(drones, {**traffic, **extras})
    clip_dir = out / "clips" / clip["name"]
    frames = clip_dir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    boxes, observations = {}, []
    with apply_environment(scene, clip.get("env", {}), airframes.assets) as applied_env:
        setup_s = startup_s + perf_counter() - start
        print(f"{clip['name']}: {count} frames, {clip['scenario']}, {len(drones)} drones, setup {setup_s:.2f}s",
              flush=True)
        frame_seconds = _render_rgb(scene, frames, count)
    for frame in range(1, count + 1):
        frame_start = perf_counter()
        scene.frame_set(frame)
        boxes[frame], rows = masks.frame(drones, frame, width, height)
        observations.extend(rows)
        frame_seconds[frame - 1] += perf_counter() - frame_start
    masks.end_clip()
    _prune([*drones.values(), *traffic.values(), *extras.values()])
    for material in paints:
        if not material.users:
            bpy.data.materials.remove(material)
    for obj, hidden in original_occluders.items():
        obj.hide_render = hidden
    scene.camera = original_camera
    data = camera.data
    bpy.data.objects.remove(camera, do_unlink=True)
    bpy.data.cameras.remove(data)

    post_start = perf_counter()
    lens_occlusion = masks.post_process(clip, frames, boxes)
    if clip["hazards"]["noise"]:
        _noise(ffmpeg, frames, count, clip["hazards"]["noise"], clip["seed"])
    _write_yolo(out / "yolo", clip["name"], frames, boxes, width, height)
    gt = [f"{box.mot(frame)}\n" for frame, items in boxes.items() for box in items]
    (clip_dir / "gt.txt").write_text("".join(gt), encoding="utf-8")
    with (clip_dir / "visibility.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "id", "visible_frac", "in_frame_frac"))
        for row in observations:
            writer.writerow((row.frame, row.track_id, f"{row.visible_frac:.6f}", f"{row.in_frame_frac:.6f}"))
    stats, intervals = visibility_summary(observations)
    per_frame = sum(frame_seconds) / count
    conditions = {**clip, "drones": report, "n_drones": len(drones),
                  "distractor_tracks": [{k: v for k, v in track.items() if k != "positions"}
                                        for track in clip["distractor_tracks"]],
                  "factor_status": stub_report(clip, applied_env, missing, preview=clip["preview"],
                                               post_fx_done=True),
                  "lens_occlusion": lens_occlusion,
                  "visible_fraction_stats": stats, "hidden_intervals": intervals,
                  "setup_s": setup_s, "s_per_frame": per_frame,
                  "timing": {"setup_s": setup_s, "base_build_s": build_s, "s_per_frame": per_frame,
                             "first_frame_s": frame_seconds[0],
                             "steady_s_per_frame": sum(frame_seconds[1:]) / (count - 1) if count > 1 else None}}
    if applied_env is not None:
        conditions["env_applied"] = applied_env
    manifest = clip_dir / "conditions.json"
    manifest.write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
    encode_video(ffmpeg, clip_dir, clip["fps"], count)
    preview_frames = make_previews(ffmpeg, clip_dir, count, boxes, width, height, observations=observations)
    _remove_stale(clip_dir / "preview", r"\d{5,}\.jpg", {f"{frame:05d}.jpg" for frame in preview_frames})
    _remove_stale(frames, r"\d{6,}\.jpg", {f"{frame:06d}.jpg" for frame in boxes})
    conditions["timing"]["postprocess_s"] = perf_counter() - post_start
    manifest.write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
    print(f"{clip['name']}: {len(gt)} boxes, {per_frame:.3f} s/frame", flush=True)
    return sum(frame_seconds)


def render_run(out, clips, assets, start, build_s):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg with libx264 and drawtext is required on PATH")
    yolo = out / "yolo"
    for folder in ("images", "labels"):
        (yolo / folder).mkdir(parents=True, exist_ok=True)
    (yolo / "data.yaml").write_text(
        f"path: {json.dumps(yolo.as_posix(), ensure_ascii=False)}\ntrain: images\nval: images\nnames:\n  0: drone\n",
        encoding="utf-8")
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    airframes = Airframes(scene, assets)
    elapsed = 0
    temp = out / f"_masks_{uuid4().hex[:8]}"
    temp.mkdir()
    try:
        masks = ShotMaskRenderer(scene, temp)
        for i, clip in enumerate(clips):
            elapsed += render_clip(out, clip, scene, masks, airframes, ffmpeg,
                                   time() - start if i == 0 else 0, build_s if i == 0 else 0)
    finally:
        for path in temp.iterdir():
            path.unlink()
        temp.rmdir()
    names = [clip["name"] for clip in clips]
    names.extend(folder.name for folder in sorted((out / "clips").iterdir())
                 if folder.name not in names and (folder / "strip.jpg").is_file())
    contact_sheet(ffmpeg, out, names)
    n = sum(clip["n_frames"] for clip in clips)
    print(f"{len(clips)} clips, {n} frames, {elapsed / n:.3f} s/frame", flush=True)


def main(argv=None):
    started = time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--clips", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--name", help="Clip prefix, defaulting to the output directory name")
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    try:
        if args.job:
            job = json.loads(args.job.read_text(encoding="utf-8"))
            render_run(Path(job["out"]), job["clips"], assets_root(job["assets_root"]),
                       job["launch_time"], job["build_s"])
            return
        if not args.out or args.clips < 1:
            parser.error("Preset mode needs --out and a positive --clips")
        preset = load_preset(args.preset, args.overrides)
        assets = assets_root(args.assets_root or preset["assets_root"])
        out = args.out.resolve()
        prefix = checked_name(args.name or out.name, "Clip prefix")
        blend = SCENE_DIR / "base_village.blend"
        metadata_path = blend.with_suffix(".objects.json")
        build_s = 0
        if not blend.is_file() or not metadata_path.is_file():
            start_build = perf_counter()
            build(blend, assets)
            build_s = perf_counter() - start_build
            started += build_s
        elif bpy.data.filepath != str(blend):
            bpy.ops.wm.open_mainfile(filepath=str(blend))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        clips = []
        for i in range(args.clips):
            seed = args.seed * 100000 + i
            settings = sample_preset(preset, seed)
            shot = preset_shot(settings, metadata)
            shot["seed"] = seed
            plan = plan_shot(shot, f"{prefix}_{i:04d}", metadata,
                             (settings["width"], settings["height"]), samples=settings["samples"])
            settings.pop("assets_root")
            clips.append({**settings, **plan, "run_seed": args.seed, "clip_index": i})
        render_run(out, clips, assets, started, build_s)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
