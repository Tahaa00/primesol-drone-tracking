#!/usr/bin/env python3
"""Draw a finished Fara detection.txt or archived MOT file onto its source video.

Each box is drawn on its own frame number from the MOT, so output-support
buffering or backfill (which release boxes late) cannot shift boxes in time.
The tracker pipeline itself stays headless; this script never changes tracks.

    python scripts/render_mot_video.py --video video.mp4 --out tracked.mp4 --title "Pi 5 + Hailo-8"
"""
from __future__ import annotations

import argparse
import colorsys
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.mot_io import is_empty_frame, mot_rows


def color(identity: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR colour per ID (golden-ratio hue steps)."""
    return tuple(int(v * 255) for v in colorsys.hsv_to_rgb(identity * .61803398875 % 1, .7, 1)[::-1])


def load_mot(path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    rows: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with Path(path).open(encoding="utf-8") as stream:
        for row in mot_rows(stream):
            frame, identity = map(int, row[:2])
            boxes = rows[frame]
            if not is_empty_frame(row):
                boxes.append((identity, *row[2:6]))
    return rows


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    # H.264 plays everywhere; fall back to MPEG-4 where OpenCV has no H.264 encoder.
    for fourcc in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise ValueError('Cannot open an MP4 video writer')


def render(video: Path, mot: Path, out: Path, title: str = '') -> dict:
    video, mot, out = Path(video), Path(mot), Path(out)
    if out.resolve() in (video.resolve(), mot.resolve()):
        raise ValueError('Output must differ from the video and MOT paths')
    rows = load_mot(mot)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Cannot open source video')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + '.partial' + out.suffix)
    writer = open_writer(partial, fps, (width, height))
    scale, font = max(height / 1080, .35), cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, round(2 * scale))
    frames = drawn = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            boxes = rows.get(frames, [])
            for identity, left, top, box_w, box_h in boxes:
                c = color(identity)
                p1 = (int(round(left)), int(round(top)))
                p2 = (int(round(left + box_w)), int(round(top + box_h)))
                cv2.rectangle(frame, p1, p2, c, max(2, round(3 * scale)))
                label = f'ID {identity}'
                (tw, th), base = cv2.getTextSize(label, font, .8 * scale, thick)
                ty = p1[1] - 8 if p1[1] - th - 12 > 0 else p2[1] + th + 8
                cv2.rectangle(frame, (p1[0], ty - th - 6), (p1[0] + tw + 8, ty + base), c, -1)
                cv2.putText(frame, label, (p1[0] + 4, ty - 2), font, .8 * scale, (0, 0, 0), thick, cv2.LINE_AA)
                drawn += 1
            hud = f'frame {frames}   tracked boxes: {len(boxes)}' + (f'   {title}' if title else '')
            (tw, th), _ = cv2.getTextSize(hud, font, .7 * scale, thick)
            cv2.rectangle(frame, (10, 10), (30 + tw, 30 + th), (20, 20, 20), -1)
            cv2.putText(frame, hud, (20, 20 + th), font, .7 * scale, (240, 240, 240), thick, cv2.LINE_AA)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    total = sum(map(len, rows.values()))
    if not frames or drawn != total:
        partial.unlink(missing_ok=True)
        raise ValueError(f'MOT has {total} rows but only {drawn} fall inside the {frames} decoded frames')
    if any(frame < 1 or frame > frames for frame in rows):
        partial.unlink(missing_ok=True)
        raise ValueError('MOT records a frame outside the source video')
    partial.replace(out)
    return {'frames': frames, 'boxes': drawn, 'width': width, 'height': height, 'fps': fps}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video', required=True, type=Path, help='Source video the MOT was produced from')
    parser.add_argument('--mot', type=Path, help='Prediction file (defaults to detection.txt next to the source video)')
    parser.add_argument('--out', required=True, type=Path, help='Annotated MP4 to write')
    parser.add_argument('--title', default='', help='Optional text in the top-left label')
    args = parser.parse_args(argv)
    try:
        print(render(args.video, args.mot or args.video.with_name("detection.txt"), args.out, args.title))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
