"""Sanity-check the labels of a generator output folder.

    python -m synth.check_labels OUT_DIR

For every OUT_DIR/clips/<name>: gt.txt exists and parses, boxes lie inside 1920x1080, number of ids,
share of frames with a box, frame count equals clip.mp4. Writes OUT_DIR/labels_contact_sheet.jpg
(small grid of preview frames). Exit code 1 if any clip has a problem.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1920, 1080


def check_clip(d: Path) -> dict:
    """Return dict(name, problems=[...], frames, ids, with_box_pct, rows)."""
    r = dict(name=d.name, problems=[], frames=0, ids=0, with_box_pct=0.0, rows=0)
    gt = d / "gt.txt"
    if not gt.exists():
        r["problems"].append("gt.txt missing")
        return r
    rows = []
    for n, line in enumerate(gt.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            v = [float(x) for x in line.split(",")]
            if len(v) < 6:
                raise ValueError
            rows.append(v[:6])
        except ValueError:
            r["problems"].append(f"gt.txt line {n} does not parse")
            return r
    r["rows"] = len(rows)
    if not rows:
        r["problems"].append("gt.txt is empty")
    a = np.array(rows) if rows else np.zeros((0, 6))
    if len(a):
        fr, tid, x, y, w, h = a.T
        bad = int(((x < -0.5) | (y < -0.5) | (x + w > W + 0.5) | (y + h > H + 0.5) | (w <= 0) | (h <= 0)).sum())
        if bad:
            r["problems"].append(f"{bad} boxes outside {W}x{H} or empty")
        r["ids"] = len(set(tid.astype(int).tolist()))
    clip = d / "clip.mp4"
    n_frames = 0
    if not clip.exists():
        r["problems"].append("clip.mp4 missing")
    else:
        cap = cv2.VideoCapture(str(clip))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n_frames <= 0:
            r["problems"].append("clip.mp4 cannot be read")
    r["frames"] = n_frames
    if len(a) and n_frames > 0:
        frames_with = len(set(a[:, 0].astype(int).tolist()))
        r["with_box_pct"] = 100.0 * frames_with / n_frames
        if a[:, 0].max() > n_frames or a[:, 0].min() < 1:
            r["problems"].append(f"gt frame numbers outside 1..{n_frames}")
        if frames_with > n_frames:
            r["problems"].append("more labelled frames than video frames")
    return r


def contact_sheet(clips: list[Path], out: Path, cols: int = 5, cell=(320, 180)) -> bool:
    tiles = []
    for d in clips:
        imgs = sorted((d / "preview").glob("*.jpg"))
        if not imgs:
            continue
        im = cv2.imread(str(imgs[len(imgs) // 2]))
        if im is None:
            continue
        im = cv2.resize(im, cell)
        cv2.putText(im, d.name[-18:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return False
    tiles = tiles[:40]
    cols = min(cols, len(tiles))
    rows = -(-len(tiles) // cols)
    sheet = np.zeros((rows * cell[1], cols * cell[0], 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * cell[1]:(r + 1) * cell[1], c * cell[0]:(c + 1) * cell[0]] = t
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    clips = sorted(d for d in (out / "clips").glob("*") if d.is_dir()) if (out / "clips").is_dir() else []
    if not clips:
        print(f"No clips found in {out / 'clips'}. Make some first (START_SYNTH.bat, choice 1).")
        return 1
    n_bad = 0
    for d in clips:
        r = check_clip(d)
        status = "OK" if not r["problems"] else "PROBLEM"
        n_bad += bool(r["problems"])
        print(f"{status:8s} {r['name']}: {r['frames']} frames, {r['ids']} ids, "
              f"{r['with_box_pct']:.0f}% frames with a box, {r['rows']} boxes"
              + ("  <- " + "; ".join(r["problems"]) if r["problems"] else ""))
    sheet = out / "labels_contact_sheet.jpg"
    if contact_sheet(clips, sheet):
        print(f"Contact sheet: {sheet}")
    print(f"Summary: {len(clips) - n_bad}/{len(clips)} clips OK, {n_bad} with problems")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
