"""Run a YOLO detector and CameraMotion once per video and cache outputs to .npz.

Cache contract (<out>/<video>.npz):
  frames:      int64 (n_frames,), 1-based frame numbers
  boxes:       float64 (M, 4), x1,y1,x2,y2 in full-res image px
  scores:      float64 (M,)
  frame_index: int64 (M,), 1-based frame each detection belongs to
  T:           float64 (n_frames, 2, 3), chained image->sky affine transform
  blind:       bool (n_frames,)
  width:       int64 scalar
  height:      int64 scalar
  n_frames:    int64 scalar
  fps:         float64 scalar
  stab_ms:     float64 (n_frames,), stabiliser ms per frame
"""
from __future__ import annotations

import argparse
import configparser
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.evaluation import discover_videos, resolve_device
from primesol.stabilize import CameraMotion

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _natural_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _list_images(directory: Path) -> list[Path]:
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_natural_key,
    )


def _read_seqinfo_fps(directory: Path) -> float | None:
    for candidate in (directory / "seqinfo.ini", directory.parent / "seqinfo.ini"):
        if not candidate.is_file():
            continue
        parser = configparser.ConfigParser()
        try:
            parser.read(candidate)
            if parser.has_option("Sequence", "frameRate"):
                fps = float(parser.get("Sequence", "frameRate"))
                if math.isfinite(fps) and fps > 0:
                    return fps
        except (configparser.Error, ValueError):
            continue
    return None


def discover_sources(root: Path | str) -> list[tuple[str, Path, str]]:
    """Discover sequences as (name, path, kind) where kind is 'video' or 'images'.

    Reuses ``discover_videos`` for standard per-sequence folders, and also
    supports a single video file, a directory of .mp4/.avi/.mov/.mkv files, or
    image-sequence folders (frames directly inside the folder or in img1/).
    """
    root = Path(root)
    if root.is_file():
        if root.suffix.lower() in VIDEO_EXTS:
            return [(root.stem, root, "video")]
        raise ValueError(f"Unsupported video file: {root.name}")
    if not root.is_dir():
        raise ValueError(f"Videos path does not exist: {root}")

    found: dict[str, tuple[str, Path, str]] = {}

    # 1. Standard per-sequence folders via primesol.evaluation.discover_videos.
    for name, video_path, _gt in discover_videos(root):
        found[name] = (name, video_path, "video")

    # 2. Direct video files in root (skip preview*).
    for entry in sorted(root.iterdir()):
        if (
            entry.is_file()
            and entry.suffix.lower() in VIDEO_EXTS
            and not entry.name.lower().startswith("preview")
        ):
            found.setdefault(entry.stem, (entry.stem, entry, "video"))

    # 3. Subfolders containing image sequences (directly or under img1/).
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name in found:
            continue
        img1 = folder / "img1"
        if img1.is_dir() and _list_images(img1):
            found[folder.name] = (folder.name, img1, "images")
        elif _list_images(folder):
            found[folder.name] = (folder.name, folder, "images")

    # 4. Fallback: root itself is a single image folder.
    if not found and _list_images(root):
        found[root.name] = (root.name, root, "images")

    if not found:
        raise ValueError(f"No video files or image sequences found under: {root}")
    return [found[k] for k in sorted(found)]


def _open_frame_stream(source_path: Path, kind: str, default_fps: float):
    """Return (fps, frame_generator) for a video file or image folder."""
    if kind == "video":
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Cannot open video: {source_path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else float(default_fps)

        def _gen_video():
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    yield frame
            finally:
                cap.release()

        return fps, _gen_video()

    if kind == "images":
        images = _list_images(source_path)
        if not images:
            raise ValueError(f"No image frames found in: {source_path}")
        numbers = [re.search(r"(\d+)$", path.stem) for path in images]
        if any(numbers):
            if (not all(numbers)
                    or [int(match[1]) for match in numbers] != list(range(1, len(images) + 1))):
                raise ValueError("Image frame numbers must be consecutive starting at 1; missing or duplicate frames")
        for candidate in (source_path / "seqinfo.ini", source_path.parent / "seqinfo.ini"):
            if not candidate.is_file():
                continue
            parser = configparser.ConfigParser()
            parser.read(candidate)
            if parser.has_option("Sequence", "seqLength"):
                declared = parser.getint("Sequence", "seqLength")
                if declared != len(images):
                    raise ValueError(f"seqLength={declared} but found {len(images)} image frames")
                break
        fps = _read_seqinfo_fps(source_path) or float(default_fps)

        def _gen_images():
            for img_path in images:
                frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Failed to read image frame: {img_path}")
                yield frame

        return fps, _gen_images()

    raise ValueError(f"Unknown source kind: {kind}")


def cache_sequence(
    name: str,
    source_path: Path,
    kind: str,
    model,
    out_dir: Path,
    imgsz: int = 832,
    conf: float = 0.05,
    device: str = "mps",
    default_fps: float = 30.0,
) -> dict:
    """Run detector + CameraMotion over one sequence and save <out_dir>/<name>.npz."""
    fps, frame_stream = _open_frame_stream(source_path, kind, default_fps)
    cm = CameraMotion(fps=fps)

    box_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    frame_idx_chunks: list[np.ndarray] = []
    T_list: list[np.ndarray] = []
    blind_list: list[bool] = []
    stab_ms_list: list[float] = []

    width = 0
    height = 0
    frame_num = 0

    for frame_bgr in frame_stream:
        frame_num += 1
        if frame_num == 1:
            height, width = frame_bgr.shape[:2]
        elif frame_bgr.shape[:2] != (height, width):
            raise ValueError(f"Sequence '{name}' frame {frame_num} dimensions "
                             f"{frame_bgr.shape[1]}x{frame_bgr.shape[0]} differ from {width}x{height}")

        result = model.predict(
            frame_bgr,
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
        )[0]
        boxes_obj = result.boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy = boxes_obj.xyxy.cpu().numpy().astype(np.float64, copy=False).reshape(-1, 4)
            confs = boxes_obj.conf.cpu().numpy().astype(np.float64, copy=False).reshape(-1)
            box_chunks.append(xyxy)
            score_chunks.append(confs)
            frame_idx_chunks.append(np.full(len(xyxy), frame_num, dtype=np.int64))
            det_for_stab: np.ndarray | None = xyxy
        else:
            det_for_stab = None

        T_img2sky, blind, ms = cm.update(frame_bgr, det_boxes_xyxy=det_for_stab)
        T_list.append(np.asarray(T_img2sky, dtype=np.float64))
        blind_list.append(bool(blind))
        stab_ms_list.append(float(ms))

    if frame_num == 0:
        raise ValueError(f"Sequence '{name}' yielded 0 frames ({source_path})")

    n_frames = frame_num
    frames_arr = np.arange(1, n_frames + 1, dtype=np.int64)
    if box_chunks:
        boxes_arr = np.concatenate(box_chunks, axis=0).astype(np.float64, copy=False)
        scores_arr = np.concatenate(score_chunks, axis=0).astype(np.float64, copy=False)
        frame_index_arr = np.concatenate(frame_idx_chunks, axis=0).astype(np.int64, copy=False)
    else:
        boxes_arr = np.zeros((0, 4), dtype=np.float64)
        scores_arr = np.zeros((0,), dtype=np.float64)
        frame_index_arr = np.zeros((0,), dtype=np.int64)

    T_arr = np.stack(T_list, axis=0).astype(np.float64, copy=False)
    blind_arr = np.asarray(blind_list, dtype=np.bool_)
    stab_ms_arr = np.asarray(stab_ms_list, dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.npz"
    np.savez_compressed(
        out_path,
        frames=frames_arr,
        boxes=boxes_arr,
        scores=scores_arr,
        frame_index=frame_index_arr,
        T=T_arr,
        blind=blind_arr,
        width=np.int64(width),
        height=np.int64(height),
        n_frames=np.int64(n_frames),
        fps=np.float64(fps),
        stab_ms=stab_ms_arr,
    )

    mean_ms = float(np.mean(stab_ms_arr))
    p95_ms = float(np.percentile(stab_ms_arr, 95))
    return {
        "video": name,
        "out_path": out_path,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "fps": fps,
        "n_dets": int(len(scores_arr)),
        "n_blind": int(np.count_nonzero(blind_arr)),
        "stab_ms_mean": mean_ms,
        "stab_ms_p95": p95_ms,
        "stab_ms": stab_ms_arr,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--videos",
        required=True,
        help="Root directory with one folder or video file per sequence, or image folders.",
    )
    parser.add_argument("--weights", required=True, help="Path to YOLO .pt weights.")
    parser.add_argument("--out", required=True, help="Output directory for <video>.npz files.")
    parser.add_argument("--imgsz", type=int, default=832, help="Detector inference size (default: 832).")
    parser.add_argument("--conf", type=float, default=0.05, help="Detector confidence threshold (default: 0.05).")
    parser.add_argument("--device", default="mps", help="Torch device (default: mps).")
    parser.add_argument("--default-fps", type=float, default=30.0, help="Fallback FPS for image folders or missing video FPS.")
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or not (0.0 <= args.conf <= 1.0):
        parser.error("--imgsz must be positive and --conf must be in [0, 1]")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    sequences = discover_sources(args.videos)
    device, device_name = resolve_device(args.device)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Caching {len(sequences)} sequence(s) on {device_name} "
        f"(imgsz={args.imgsz}, conf={args.conf}) -> {out_dir}",
        flush=True,
    )
    all_stab_ms: list[np.ndarray] = []
    for name, source_path, kind in sequences:
        summary = cache_sequence(
            name=name,
            source_path=source_path,
            kind=kind,
            model=model,
            out_dir=out_dir,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            default_fps=args.default_fps,
        )
        all_stab_ms.append(summary["stab_ms"])
        print(
            f"  {summary['video']}: {summary['n_frames']} frames "
            f"({summary['width']}x{summary['height']}@{summary['fps']:.2f} fps), "
            f"{summary['n_dets']} dets, blind={summary['n_blind']}, "
            f"stab_ms mean={summary['stab_ms_mean']:.2f} p95={summary['stab_ms_p95']:.2f} "
            f"-> {summary['out_path'].name}",
            flush=True,
        )

    if len(all_stab_ms) > 1:
        combined = np.concatenate(all_stab_ms)
        print(
            f"  OVERALL: {len(combined)} frames, "
            f"stab_ms mean={float(np.mean(combined)):.2f} "
            f"p95={float(np.percentile(combined, 95)):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
