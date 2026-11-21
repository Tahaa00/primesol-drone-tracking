#!/usr/bin/env python3
"""Cache per-frame negative-information P_D maps, without loading a detector.

Usage: python scripts/cache_pd_maps.py VIDEO_FOLDER --out CACHE_FOLDER
Each <video>_pd.npz has maps (uint8, frames x rows x cols), fps, and grid.
Load maps[frame].astype(float32)/255 before set_pd_map(). Nested folders are
mirrored under --out so identically named videos do not overwrite each other.
Preview videos are skipped. --cache-dir validates source frame count, FPS and
dimensions; maps include 1-based frames and image dimensions for replay checks.
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.cloud import texture_pd_map


def cache_video(video, destination, grid=(18, 32), sky_pd=0.8, tree_pd=0.2, detection_cache=None):
    """Decode every frame and return count, map milliseconds/frame and total ms/frame."""
    expected = None
    if detection_cache is not None:
        from eval_idlayer import load_cache
        expected = load_cache(Path(detection_cache))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"cannot open video: {video.name}")
    maps, map_seconds = [], 0.0
    started = perf_counter()
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"invalid fps: {video.name}")
        width, height_px = (int(cap.get(prop)) for prop in
                            (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if expected is not None and (not np.isclose(fps, float(expected['fps'])) or
                (width, height_px) != (int(expected['width']), int(expected['height']))):
            raise ValueError(f"video/cache metadata mismatch: {video.name}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height = max(1, round(frame.shape[0] * 320 / frame.shape[1]))
            small = cv2.resize(frame, (320, height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            start = perf_counter()
            pd = texture_pd_map(gray, grid=grid, sky_pd=sky_pd, tree_pd=tree_pd)
            map_seconds += perf_counter() - start
            maps.append(np.rint(pd * 255).astype(np.uint8))
    finally:
        cap.release()
    if not maps:
        raise ValueError(f"no decodable frames: {video.name}")
    if expected is not None and len(maps) != int(expected['n_frames']):
        raise ValueError(f"video/cache frame count mismatch: {video.name}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, maps=np.stack(maps), fps=fps, grid=np.array(grid),
                        frames=np.arange(1, len(maps) + 1), width=width, height=height_px)
    return len(maps), map_seconds * 1000 / len(maps), (perf_counter() - started) * 1000 / len(maps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sky-pd", type=float, default=0.8)
    parser.add_argument("--tree-pd", type=float, default=0.2)
    parser.add_argument("--cache-dir", type=Path, help="Validate frame alignment against detection caches")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error("folder must be a video directory")
    videos = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
                    and not p.stem.lower().startswith("preview"))
    if not videos:
        parser.error("no videos found")
    failed = False
    for video in videos:
        relative = video.relative_to(args.folder)
        destination = args.out / relative.parent / f"{video.stem}_pd.npz"
        try:
            name = video.parent.name if video.stem == "video" else video.stem
            cache = args.cache_dir / f"{name}.npz" if args.cache_dir else None
            n, map_ms, total_ms = cache_video(video, destination, sky_pd=args.sky_pd,
                                             tree_pd=args.tree_pd, detection_cache=cache)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            failed = True
            continue
        print(f"{relative}: {n} frames, texture {map_ms:.3f} ms/frame, total {total_ms:.3f} ms/frame -> {destination.name}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
