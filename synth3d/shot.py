"""Launch headless Blender with one or more directed village shots."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter, time
from uuid import uuid4

from synth3d.shot_factors import distractor_tracks, obstacles_for_shot, plan_factors, prepare_camera
from synth3d.shot_schema import frame_size, normalize_shot, read_shot


PACKAGE = Path(__file__).resolve().parent
SCENE_DIR = PACKAGE / "scenes"
NAME = re.compile(r"[\w.-]+")


def assets_root(override=None):
    value = override or os.environ.get("SYNTH3D_ASSETS")
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Asset directory does not exist: {path}")
        return path


def resolution(value):
    try:
        return frame_size(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def checked_name(value, label):
    if not isinstance(value, str) or not NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"{label} needs a name using letters, numbers, dots, dashes, or underscores")
    return value


def _scenario(drones):
    moves = {key for drone in drones for point in drone["path"] for key in point}
    if moves & {"cross_in_front_of", "cross_behind"}:
        return "cross"
    if "through_tree" in moves:
        return "pass_behind_tree"
    if "behind" in moves:
        return "pass_behind_house"
    if "exit" in moves:
        return "exit_return"
    if len(drones) > 1 and any(drone["named_move"] == "crossing" for drone in drones):
        return "cross"
    return "free"


def plan_shot(shot, name, metadata, size=None, *, frames=None, samples=16, preview=False):
    shot = normalize_shot(shot)
    settings = shot["camera"]
    camera_name = settings["spot"]
    if camera_name not in metadata["cameras"]:
        raise ValueError(f"{name}: Unknown camera {camera_name!r}")
    width, height = size or settings["resolution"] or ((640, 360) if preview else (1920, 1080))
    camera_spec = metadata["cameras"][camera_name]
    camera, projection = prepare_camera(camera_spec, settings, width, height)
    seconds, fps = settings["duration"], settings["fps"]
    count = frames if frames is not None else max(1, round(seconds * fps))
    step = 1 / fps if frames is None else seconds / (count - 1) if count > 1 else 0
    times = [min(seconds, max(0, i * step)) for i in range(-1, count + 1)]
    toggles, objects = obstacles_for_shot(shot["obstacles"], metadata["objects"])
    airframes, drones = plan_factors(shot, camera, objects, times)
    traffic = distractor_tracks(shot, camera, objects, times)
    return {"name": name, "scene": shot["scene"], "camera": camera_name,
            "camera_settings": {**settings, "resolution": [width, height]}, "projection": projection,
            "blender_camera": camera_spec.get("blender_object", camera_name),
            "scenario": shot["scenario"] or _scenario(drones),
            "seconds": seconds, "fps": fps, "width": width, "height": height, "n_frames": count,
            "sample_step_s": step, "preview": preview, "samples": samples, "engine": shot["engine"],
            "seed": shot["seed"], "look": shot["look"], "drones": airframes,
            "distractors": shot["distractors"], "distractor_tracks": traffic, "env": shot["env"],
            "obstacles": shot["obstacles"], "occluder_toggles": toggles,
            "rain": shot["rain"], "hazards": shot["hazards"]}


def _scene_files(blender, scene_dir, name, assets):
    blend = scene_dir / f"{name}.blend"
    metadata = blend.with_suffix(".objects.json")
    if name != "base_village" and not metadata.is_file():
        metadata = scene_dir / "world_manifest.json"
    build_s = 0.0
    if not blend.is_file() or not metadata.is_file():
        if name != "base_village":
            raise ValueError(f"Expected {blend} and {metadata}")
        cmd = [blender, "-b", "--factory-startup", "-t", "8", "--python-exit-code", "1",
               "--python", str(PACKAGE / "build_base_scene.py"), "--", "--out", str(blend)]
        if assets:
            cmd += ["--assets-root", str(assets)]
        started = perf_counter()
        subprocess.run(cmd, check=True)
        build_s = perf_counter() - started
    return blend, json.loads(metadata.read_text(encoding="utf-8")), build_s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--res", type=resolution)
    parser.add_argument("--frames", type=int, help="Sample this many frames evenly over the whole shot")
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="A.B=VALUE")
    args = parser.parse_args(argv)
    if not 1 <= args.samples <= 4096 or args.frames is not None and args.frames < 1:
        parser.error("--samples must be in 1..4096 and --frames must be positive")
    blender = shutil.which(str(Path(args.blender).expanduser()))
    if not blender:
        parser.error("Blender must be on PATH or set with --blender or BLENDER")
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg with libx264 and drawtext is required on PATH")
    try:
        assets = assets_root(args.assets_root)
        shots = [read_shot(path, args.overrides) for path in args.shot]
        scenes = {checked_name(shot.get("scene"), "Scene") for shot in shots}
        names = [checked_name(path.stem, "Shot") for path in args.shot]
        if len(scenes) != 1 or len(names) != len(set(names)):
            raise ValueError("Batch shots must use the same scene and distinct filenames")
        blend, metadata, build_s = _scene_files(blender, args.scene_dir.resolve(), scenes.pop(), assets)
        clips = [plan_shot(shot, name, metadata, args.res, frames=args.frames, samples=args.samples,
                           preview=args.preview) for shot, name in zip(shots, names)]
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        job = out / f"_shot_{uuid4().hex}.json"
        try:
            job.write_text(json.dumps({"out": str(out), "assets_root": str(assets) if assets else None,
                                       "clips": clips, "build_s": build_s, "launch_time": time()}),
                           encoding="utf-8")
            env = {**os.environ, "SYNTH3D_POST_FX_PYTHON": sys.executable}
            subprocess.run([blender, "-b", str(blend), "-t", "8", "--python-exit-code", "1",
                            "--python", str(PACKAGE / "make_scene.py"), "--", "--job", str(job)],
                           check=True, env=env)
        finally:
            job.unlink(missing_ok=True)
    except (ValueError, OSError, subprocess.SubprocessError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
