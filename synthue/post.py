"""Finish an Unreal render into a synth3d-style clip folder (no Unreal needed).

Input  render_dir/rgb/NNNN.png        final colour (frame numbering 0- or 1-based, detected)
       render_dir/objectid/NNNN.exr   Object-ID pass (layers ActorHitProxyMask00/01/02,
                                      RGBA = id_a, cov_a, id_b, cov_b; id = uint32 bits in float32)
Output out_clip_dir/frames/NNNNNN.jpg, clip.mp4, gt.txt (MOT, 1-based frames), visibility.csv,
       conditions.json, preview/ + strip.jpg, and YOLO samples (every 5th frame, class 0) in
       <out>/yolo (when out_clip_dir is <out>/clips/<name>) or out_clip_dir/yolo.

Labels come from visible pixels of the ID pass (coverage >= 0.5). Actor labels are
`drone_<id>` / `distractor_<id>`; ids are decoded from the cryptomatte manifest in the EXR
header, with the MurmurHash3_32 of the expected labels as fallback. Without ID EXRs the boxes
come from a pinhole projection of a sphere of radius wingspan/2 and conditions.json gets
`labels_source: projection` (no occlusion, so visible_frac == in_frame_frac).

visibility.csv: in_frame_frac = share of the projected disc inside the image; visible_frac =
visible ID pixels / projected disc area, clipped to 1. The disc is larger than the real
silhouette, so visible_frac is approximate (typically < 1 even for an unoccluded drone).
A box is written when the track has at least MIN_PIXELS visible pixels.
"""

import argparse
import csv
from collections import defaultdict
import json
from math import pi, tan
from pathlib import Path
import re
import shutil
import subprocess

import cv2
import numpy as np

from synth3d.labels import Box, Visibility, visibility_summary
from synth3d.make_strip import encode_video, make_previews
from synth3d.post_fx import Region, process_frames, read_rgb, write_rgb
from synthue.plan import pose_camera

try:
    import OpenEXR
except ImportError:  # the package is only needed for real ID EXRs
    OpenEXR = None

MIN_COVERAGE = .5
MIN_PIXELS = 4
LAYERS = ("ActorHitProxyMask00", "ActorHitProxyMask01", "ActorHitProxyMask02")
LABEL = re.compile(r"(drone|distractor)_0*(\d+)")
FRAME_NUMBER = re.compile(r"(\d+)$")


# ---------------------------------------------------------------- ID decoding
def murmur3_32(data, seed=0):
    """MurmurHash3 x86 32-bit (what Unreal's HashNameToId uses)."""
    c1, c2, mask = 0xCC9E2D51, 0x1B873593, 0xFFFFFFFF
    h, length = seed, len(data)
    for i in range(0, length - length % 4, 4):
        k = int.from_bytes(data[i:i + 4], "little")
        k = (k * c1) & mask
        k = ((k << 15) | (k >> 17)) & mask
        h ^= (k * c2) & mask
        h = ((h << 13) | (h >> 19)) & mask
        h = (h * 5 + 0xE6546B64) & mask
    tail = data[length - length % 4:]
    if tail:
        k = int.from_bytes(tail, "little")
        k = (k * c1) & mask
        k = ((k << 15) | (k >> 17)) & mask
        h ^= (k * c2) & mask
    h ^= length
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & mask
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & mask
    return h ^ (h >> 16)


def ue_id(name):
    """Unreal HashNameToId: Murmur3 of the label, avoiding float exponent 0 / 0xFF."""
    h = murmur3_32(name.encode("utf-8"))
    return h ^ (1 << 23) if (h >> 23) & 0xFF in (0, 0xFF) else h


def read_id_exr(path):
    """Read one Object-ID EXR. Returns (planes, manifest).

    planes: list of (ids uint32 HxW, coverage float32 HxW) pairs; manifest: {label: hash hex}.
    """
    if OpenEXR is None:
        raise RuntimeError("The OpenEXR package is required to read Object-ID EXRs (pip install OpenEXR)")
    with OpenEXR.File(str(path)) as exr:
        channels = exr.channels()
        header = exr.header()
        planes = []
        for layer in LAYERS:
            if layer in channels:  # OpenEXR 3 groups R,G,B,A of a layer into one HxWx4 array
                rgba = np.asarray(channels[layer].pixels, dtype=np.float32)
                parts = [rgba[..., i] for i in range(rgba.shape[-1])]
            elif f"{layer}.R" in channels:
                parts = [np.asarray(channels[f"{layer}.{c}"].pixels, dtype=np.float32) for c in "RGBA"
                         if f"{layer}.{c}" in channels]
            else:
                continue
            for i in range(0, len(parts) - 1, 2):
                planes.append((np.ascontiguousarray(parts[i]).view(np.uint32), parts[i + 1]))
        manifest = {}
        for key, value in header.items():
            if isinstance(key, str) and key.startswith("cryptomatte/") and key.endswith("/manifest"):
                text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
                manifest.update(json.loads(text))
    return planes, manifest


def expected_hashes(track_ids):
    """{uint32 hash: track id} for the labels we expect (both drone_1 and drone_001 spellings)."""
    result = {}
    for tid in track_ids:
        prefix = "drone" if tid < 101 else "distractor"
        for name in (f"{prefix}_{tid}", f"{prefix}_{tid:03d}"):
            result[ue_id(name)] = tid
    return result


def decode_coverage(planes, manifest, track_ids):
    """{track id: coverage HxW float32} summed over all ID layers."""
    lookup = expected_hashes(track_ids)
    for name, value in manifest.items():
        match = LABEL.fullmatch(name)
        if match:
            lookup[int(value, 16)] = int(match.group(2))
    shape = planes[0][0].shape if planes else (0, 0)
    cover = {}
    for ids, cov in planes:
        for h, tid in lookup.items():
            hit = ids == np.uint32(h)
            if hit.any():
                cover.setdefault(tid, np.zeros(shape, np.float32))[hit] += cov[hit]
    return cover


# ---------------------------------------------------------------- projection
def _camera_at(plan, index):
    cam = plan["camera"]
    width, height = plan["resolution"]
    pose = cam["track"][index] if cam.get("track") else (*cam["pos"], cam["yaw_deg"], cam["pitch_deg"], cam["roll_deg"])
    return pose_camera(pose[:3], pose[3], pose[4], pose[5], cam["hfov_deg"], width / height)


def project_disc(camera, point, wingspan, width, height, grid=24):
    """(cx, cy, radius_px, area_px, in_frame_frac) of the sphere of radius wingspan/2, or None."""
    try:
        u, v, depth = camera.project(point)
    except ValueError:
        return None
    fx = (width / 2) / tan(np.radians(camera.hfov_deg) / 2)
    radius = max(fx * (wingspan / 2) / depth, 1e-6)
    cx, cy = u * width, v * height
    axis = (np.arange(grid) + .5) / grid * 2 - 1
    gx, gy = np.meshgrid(axis, axis)
    inside = gx ** 2 + gy ** 2 <= 1
    px, py = cx + gx[inside] * radius, cy + gy[inside] * radius
    seen = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    return cx, cy, radius, pi * radius ** 2, float(seen.mean())


def _disc_box(disc, track_id, width, height):
    cx, cy, radius = disc[:3]
    left, top = max(0, int(np.floor(cx - radius))), max(0, int(np.floor(cy - radius)))
    right, bottom = min(width, int(np.ceil(cx + radius))), min(height, int(np.ceil(cy + radius)))
    if right - left < 1 or bottom - top < 1:
        return None
    return Box(track_id, left, top, right - left, bottom - top)


# ---------------------------------------------------------------- frame discovery
def _numbered(folder, suffix):
    files = {}
    for path in Path(folder).glob(f"*{suffix}") if Path(folder).is_dir() else ():
        match = FRAME_NUMBER.search(path.stem)
        if match:
            files[int(match.group(1))] = path
    return files


def frame_files(render_dir):
    """Return ([rgb paths in order], {1-based frame: exr path}); detects 0- or 1-based numbering."""
    rgb = _numbered(Path(render_dir) / "rgb", ".png")
    if not rgb:
        raise ValueError(f"No rgb/NNNN.png frames in {render_dir}")
    first = min(rgb)
    if first not in (0, 1):
        raise ValueError(f"Frame numbering must start at 0 or 1, found {first}")
    ids = _numbered(Path(render_dir) / "objectid", ".exr")
    rgb_paths = [rgb[n] for n in sorted(rgb)]
    return rgb_paths, {n - first + 1: p for n, p in ids.items()}


# ---------------------------------------------------------------- main
def finish_clip(render_dir, plan, out_clip_dir, *, reader=None, encode=True, previews=True):
    """Build the clip folder from an Unreal render. `reader(path) -> (planes, manifest)` is injectable."""
    reader = reader or read_id_exr
    out = Path(out_clip_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    width, height = plan["resolution"]
    rgb_paths, exr_paths = frame_files(render_dir)
    count = min(plan["frames"], len(rgb_paths))
    drones = {d["id"]: d for d in plan["drones"]}
    track_ids = sorted(drones)
    all_ids = track_ids + [d["id"] for d in plan["distractors"]]
    conditions = plan["conditions"]
    step_s = conditions.get("sample_step_s") or 1 / plan["fps"]

    boxes, regions, rows, projected = {}, {}, [], 0
    for frame in range(1, count + 1):
        camera = _camera_at(plan, frame - 1)
        cover = None
        if frame in exr_paths:
            planes, manifest = reader(exr_paths[frame])
            cover = decode_coverage(planes, manifest, all_ids)
        boxes[frame], regions[frame] = [], {}
        projected += cover is None
        for tid in track_ids:
            drone = drones[tid]
            disc = project_disc(camera, drone["track"][frame - 1][:3], drone["wingspan_m"], width, height)
            in_frame = disc[4] if disc else 0.0
            if cover is not None:
                mask = cover.get(tid)
                mask = mask >= MIN_COVERAGE if mask is not None else None
                pixels = int(mask.sum()) if mask is not None else 0
                visible = min(1.0, pixels / max(disc[3], 1.0)) if disc and pixels else 0.0
                if pixels >= MIN_PIXELS:
                    ys, xs = np.nonzero(mask)
                    top, left = int(ys.min()), int(xs.min())
                    region = Region(left, top, mask[top:ys.max() + 1, left:xs.max() + 1])
                    regions[frame][tid] = region
                    boxes[frame].append(region.box(tid))
            else:
                visible = in_frame
                box = _disc_box(disc, tid, width, height) if disc and in_frame > 0 else None
                if box and box.width * box.height >= MIN_PIXELS:
                    regions[frame][tid] = Region.from_box(box)
                    boxes[frame].append(box)
            rows.append(Visibility(frame, tid, visible, in_frame))

    # Realism post-FX (rolling shutter moves boxes with the pixels; lens dirt/drops; noise).
    post = plan["post"]
    fx_camera = {"lens_dirt": post["lens_dirt"], "lens_drops": post["lens_drops"],
                 "readout_ms": post["readout_ms"], "rolling_shutter": post["rolling_shutter"]}
    rng = np.random.default_rng(plan["seed"])
    final, lens_rows = {}, []
    for frame, rgb, labels, lens in process_frames(lambda n: read_rgb(rgb_paths[n - 1]), boxes, fx_camera,
                                                   plan["seed"], step_s, regions=regions):
        if post["noise"]:
            amount = max(1, round(100 * post["noise"]))
            rgb = np.clip(rgb.astype(np.int16) + rng.integers(-amount, amount + 1, rgb.shape), 0, 255).astype(np.uint8)
        write_rgb(frames_dir / f"{frame:06d}.jpg", rgb)
        final[frame] = labels
        lens_rows.extend({"frame": frame, "id": tid, "fraction": value} for tid, value in lens.items())

    (out / "gt.txt").write_text(
        "".join(f"{box.mot(frame)}\n" for frame, items in final.items() for box in items), encoding="utf-8")
    with (out / "visibility.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "id", "visible_frac", "in_frame_frac"))
        for row in rows:
            writer.writerow((row.frame, row.track_id, f"{row.visible_frac:.6f}", f"{row.in_frame_frac:.6f}"))
    _write_yolo(out, final, width, height)

    stats, intervals = visibility_summary(rows)
    source = "projection" if projected == count else "objectid" if not projected else "mixed"
    conditions = {**conditions, "labels_source": source, "n_frames": count,
                  "visible_fraction_stats": stats, "hidden_intervals": intervals,
                  "lens_occlusion": lens_rows, "visible_frac_note": "visible px / projected disc area, approximate"}
    (out / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and encode:
        encode_video(ffmpeg, out, plan["fps"], count)
        if previews:
            try:
                make_previews(ffmpeg, out, count, final, width, height, observations=rows)
            except subprocess.CalledProcessError as exc:  # e.g. ffmpeg without drawtext
                conditions["preview_error"] = str(exc)
                (out / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
    elif encode:
        conditions["video_error"] = "ffmpeg not found on PATH"
        (out / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
    return conditions


def _write_yolo(out, boxes, width, height):
    yolo = out.parent.parent / "yolo" if out.parent.name == "clips" else out / "yolo"
    for folder in ("images", "labels"):
        (yolo / folder).mkdir(parents=True, exist_ok=True)
    (yolo / "data.yaml").write_text(
        f"path: {json.dumps(yolo.as_posix(), ensure_ascii=False)}\ntrain: images\nval: images\nnames:\n  0: drone\n",
        encoding="utf-8")
    for frame in range(1, len(boxes) + 1, 5):
        stem = f"{out.name}_{frame:05d}"
        shutil.copyfile(out / "frames" / f"{frame:06d}.jpg", yolo / "images" / f"{stem}.jpg")
        (yolo / "labels" / f"{stem}.txt").write_text(
            "".join(f"{box.yolo(width, height)}\n" for box in boxes[frame]), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("render_dir", type=Path)
    parser.add_argument("--plan", type=Path, help="plan.json (default: render_dir/plan.json)")
    parser.add_argument("--out", required=True, type=Path, help="clip folder, e.g. out/clips/crossing")
    args = parser.parse_args(argv)
    plan_path = args.plan or args.render_dir / "plan.json"
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        result = finish_clip(args.render_dir, plan, args.out)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"{args.out}: {result['n_frames']} frames, labels_source={result['labels_source']}")


if __name__ == "__main__":
    main()
