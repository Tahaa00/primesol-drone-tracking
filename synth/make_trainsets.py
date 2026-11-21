"""Build the YOLO datasets for the real-only vs real+synthetic training test.

    python -m synth.make_trainsets --clips EASY_DIR HARD_DIR --images FARA_IMG_DIR --cache CACHE_JSON \
        --synth SYNTH_OUT [SYNTH_OUT ...] --val-clip MEDIUM_DIR --out DATA_DIR [--step 3] [--ratio 1.0]

DATA_DIR/real/{images,labels}       fara labelled images + every `step`-th frame of the practice clips
DATA_DIR/synth/{images,labels}      symlink-free copy list of synthetic frames (via a .txt file list)
DATA_DIR/val/{images,labels}        held-out clip (every 5th frame) - only for Ultralytics' val loss, never trained on
DATA_DIR/real_only.yaml, real_synth.yaml
Class id 0 = drone (as in fara's labelled set).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np


def clip_frames(clip: Path, dst: Path, step: int, tag: str) -> list[str]:
    gt = np.loadtxt(clip / "gt" / "gt.txt", delimiter=",", ndmin=2)
    cap = cv2.VideoCapture(str(clip / "video.mp4"))
    out, f = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        f += 1
        if f % step:
            continue
        H, W = fr.shape[:2]
        stem = f"{tag}_{f:05d}"
        cv2.imwrite(str(dst / "images" / f"{stem}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(dst / "labels" / f"{stem}.txt", "w") as fl:
            for r in gt[gt[:, 0] == f]:
                x, y, w, h = r[2:6]
                fl.write(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        out.append(str((dst / "images" / f"{stem}.jpg").resolve()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--synth", nargs="*", default=[])
    p.add_argument("--val-clip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, default=3)
    p.add_argument("--ratio", type=float, default=1.0, help="synthetic images per real image")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    for d in ("real", "val"):
        (out / d / "images").mkdir(parents=True, exist_ok=True)
        (out / d / "labels").mkdir(parents=True, exist_ok=True)
    real = []
    for c in a.clips:
        real += clip_frames(Path(c), out / "real", a.step, Path(c).name.split("_")[-1])
    info = json.load(open(a.cache))["information"]
    labels = {os.path.basename(k): v for k, v in info.items()}
    for fn in sorted(os.listdir(a.images)):
        if fn not in labels:
            continue
        img = cv2.imread(str(Path(a.images) / fn))
        stem = f"fara_{Path(fn).stem}"
        cv2.imwrite(str(out / "real" / "images" / f"{stem}.jpg"), img)
        with open(out / "real" / "labels" / f"{stem}.txt", "w") as fl:
            for l in labels[fn]["labels"]:
                fl.write(f"0 {l[1]:.6f} {l[2]:.6f} {l[3]:.6f} {l[4]:.6f}\n")
        real.append(str((out / "real" / "images" / f"{stem}.jpg").resolve()))
    val = clip_frames(Path(a.val_clip), out / "val", 5, "val")
    synth = []
    for s in a.synth:
        synth += [str(x.resolve()) for x in sorted((Path(s) / "yolo" / "images").glob("*.jpg"))]
    random.Random(a.seed).shuffle(synth)
    synth = synth[: int(len(real) * a.ratio)]
    (out / "real_only.txt").write_text("\n".join(real) + "\n")
    (out / "real_synth.txt").write_text("\n".join(real + synth) + "\n")
    (out / "val.txt").write_text("\n".join(val) + "\n")
    for name in ("real_only", "real_synth"):
        (out / f"{name}.yaml").write_text(
            f"path: {out.resolve().as_posix()}\ntrain: {name}.txt\nval: val.txt\nnames:\n  0: drone\n")
    print(f"real {len(real)}  synth {len(synth)}  val {len(val)}")


if __name__ == "__main__":
    main()
