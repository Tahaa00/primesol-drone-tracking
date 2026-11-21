"""Make box-overlay previews and a contact strip using FFmpeg's image filters."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import shutil
import subprocess

if __package__:
    from synth3d.labels import Box, Visibility
else:
    from labels import Box, Visibility


COLORS = ("yellow", "deepskyblue", "magenta")


def select_frames(count, limit):
    if count <= limit:
        return list(range(1, count + 1))
    return [1 + round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def _ffmpeg(ffmpeg, args):
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-filter_threads", "1",
                    "-filter_complex_threads", "1", *args], check=True)


def _drawtext():
    windows = os.environ.get("WINDIR")
    if windows:
        font = Path(windows) / "Fonts" / "arial.ttf"
        if font.is_file():
            return "drawtext=fontfile='" + font.as_posix().replace(":", r"\:") + "':"
    return "drawtext="


def draw_preview(ffmpeg, source, dest, boxes, rows, width, height, title):
    status = "   ".join(f"ID {row.track_id} {row.visible_frac:.2f}" for row in rows)
    drawtext = _drawtext()
    filters = [f"{drawtext}text='{title}   {status}':x=5:y=5:fontsize=15:fontcolor=white:"
               "box=1:boxcolor=black@0.75:boxborderw=3"]
    fractions = {row.track_id: row.visible_frac for row in rows}
    for index, box in enumerate(boxes):
        color = COLORS[(box.track_id - 1) % len(COLORS)]
        label_width = 50 + 7 * max(0, len(str(box.track_id)) - 1)
        x = max(0, min(box.left + (box.width - label_width) // 2, width - label_width))
        label_top = box.top - 15 if index % 2 == 0 else box.top + box.height + 2
        y = max(0, min(height - 13, label_top))
        label = f"ID {box.track_id}"
        if box.track_id in fractions:
            label += f" {fractions[box.track_id]:.2f}"
        filters.extend([
            f"drawbox=x={box.left}:y={box.top}:w={box.width}:h={box.height}:color={color}:t=1",
            f"{drawtext}text='{label}':x={x}:y={y}:fontsize=12:fontcolor={color}:box=1:boxcolor=black@0.75",
        ])
    args = ["-i", str(source)]
    if filters:
        args += ["-vf", ",".join(filters)]
    _ffmpeg(ffmpeg, [*args, "-frames:v", "1", "-threads", "2", "-q:v", "2", str(dest)])


def contact_strip(ffmpeg, clip_dir, frames, boxes, width, height):
    args, filters, tiles = [], [], []
    crop_size = min(width, height, max(56, round(width * .12)))
    for i, frame in enumerate(frames):
        args += ["-threads", "1", "-i", str(clip_dir / "preview" / f"{frame:05d}.jpg")]
        # Keep frame context above a zoomed crop of the first visible drone.
        frame_boxes = boxes.get(frame, ())
        if frame_boxes:
            box = frame_boxes[0]
            x = min(width - crop_size, max(0, box.left + (box.width - crop_size) // 2))
            y = min(height - crop_size, max(0, box.top + (box.height - crop_size) // 2))
        else:
            x, y = (width - crop_size) // 2, (height - crop_size) // 2
        filters.extend([
            f"[{i}:v]split[a{i}][b{i}]",
            f"[a{i}]scale=320:-2,setsar=1[t{i}]",
            f"[b{i}]crop={crop_size}:{crop_size}:{x}:{y},scale=320:320:flags=neighbor,setsar=1[z{i}]",
            f"[t{i}][z{i}]vstack[tile{i}]",
        ])
        tiles.append(f"[tile{i}]")
    if len(tiles) > 1:
        filters.append("".join(tiles) + f"hstack=inputs={len(tiles)}[strip]")
    _ffmpeg(ffmpeg, [*args, "-filter_complex", ";".join(filters),
                     "-map", "[strip]" if len(tiles) > 1 else tiles[0],
                     "-frames:v", "1", "-threads", "2", "-q:v", "2", str(clip_dir / "strip.jpg")])


def key_frames(count, rows):
    result = set(select_frames(count, 5))
    partial = [row for row in rows if 0 < row.visible_frac < row.in_frame_frac - .03]
    if count > 5 and partial:
        key = min(partial, key=lambda row: (row.visible_frac < .3, row.visible_frac))
        result.add(key.frame)
    return sorted(result)


def make_previews(ffmpeg, clip_dir, count, boxes, width, height, strip_frames=None, *, observations=()):
    preview_dir = clip_dir / "preview"
    preview_dir.mkdir(exist_ok=True)
    strip_frames = strip_frames or key_frames(count, observations)
    frames = sorted(set(strip_frames) | set(select_frames(count, 10)))
    # Prefer the strip frames so every panel is backed by a preview.
    extras = [frame for frame in frames if frame not in strip_frames]
    frames = sorted(set(strip_frames) | set(extras[:10 - len(strip_frames)]))
    rows = defaultdict(list)
    for row in observations:
        rows[row.frame].append(row)
    for frame in frames:
        draw_preview(ffmpeg, clip_dir / "frames" / f"{frame:06d}.jpg",
                     preview_dir / f"{frame:05d}.jpg", boxes.get(frame, ()), rows[frame],
                     width, height, f"{clip_dir.name}   F{frame}")
    contact_strip(ffmpeg, clip_dir, strip_frames, boxes, width, height)
    return frames


def contact_sheet(ffmpeg, out, names):
    strips = [out / "clips" / name / "strip.jpg" for name in names]
    target = out / "contact_sheet.jpg"
    if len(strips) == 1:
        shutil.copyfile(strips[0], target)
        return
    args, filters, rows = [], [], []
    for i, strip in enumerate(strips):
        args.extend(["-threads", "1", "-i", str(strip)])
        filters.append(f"[{i}:v]scale=1600:-2,setsar=1[row{i}]")
        rows.append(f"[row{i}]")
    filters.append("".join(rows) + f"vstack=inputs={len(rows)}[sheet]")
    _ffmpeg(ffmpeg, [*args, "-filter_complex", ";".join(filters), "-map", "[sheet]",
                     "-frames:v", "1", "-threads", "2", "-q:v", "2", str(target)])


def encode_video(ffmpeg, clip_dir, fps, count):
    _ffmpeg(ffmpeg, ["-framerate", str(fps), "-start_number", "1", "-i",
                     str(clip_dir / "frames" / "%06d.jpg"), "-frames:v", str(count),
                     "-vf", "scale=in_range=full:out_range=limited", "-color_range", "tv",
                     "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "18",
                     "-movflags", "+faststart", str(clip_dir / "clip.mp4")])


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_dir", type=Path)
    parser.add_argument("frames", type=int, nargs="*")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg is required on PATH")
    conditions = json.loads((args.clip_dir / "conditions.json").read_text(encoding="utf-8"))
    count = conditions["n_frames"]
    if len(args.frames) > 6 or any(frame < 1 or frame > count for frame in args.frames):
        parser.error(f"Select up to six frames within 1..{count}")
    boxes = defaultdict(list)
    for line in (args.clip_dir / "gt.txt").read_text(encoding="utf-8").splitlines():
        frame, *box = map(int, line.split(",")[:6])
        boxes[frame].append(Box(*box))
    clip = conditions.get("clip", conditions)
    rows = []
    visibility = args.clip_dir / "visibility.csv"
    if visibility.is_file():
        with visibility.open(newline="", encoding="utf-8") as source:
            rows = [Visibility(int(row["frame"]), int(row["id"]), float(row["visible_frac"]),
                               float(row["in_frame_frac"])) for row in csv.DictReader(source)]
    make_previews(ffmpeg, args.clip_dir, count, boxes, clip["width"], clip["height"], args.frames,
                  observations=rows)


if __name__ == "__main__":
    main()
