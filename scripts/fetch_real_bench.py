"""Fetch + convert real drone sequences into data/real_bench/<set>/<seq>/{video.mp4, gt/gt.txt}.

Only sets with a verified licence:
  halmstad  Halmstad drone detection dataset, CC0-1.0 (repo LICENSE). Direct download from GitHub raw
            (visible videos + MATLAB label files; labels are decoded with `pip install mcos-decoder`).
  dut       DUT Anti-UAV tracking set, Apache-2.0 (repo). The README only offers Google Drive / Baidu, so
            download the `img` and `gt` archives by hand and convert with --from-dir (see docstring of
            convert_dut). No login-free direct route exists.

Output gt.txt: MOT 9 columns `frame,id,x,y,w,h,1,1,1`, 1-based frames, one drone track with id 1.

python scripts/fetch_real_bench.py --set halmstad                 # dry run: what + size
python scripts/fetch_real_bench.py --set halmstad --yes --limit 5 # small sample
python scripts/fetch_real_bench.py --set dut --from-dir PATH --yes
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

HALMSTAD_REPO = "DroneDetectionThesis/Drone-detection-dataset"
HALMSTAD_RE = re.compile(r"^Data/Video_(V|IR)/(\1_DRONE_\d+)(_LABELS\.mat|\.mp4)$")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------- pure helpers (unit-tested) ----------
def parse_box_lines(text: str) -> list[tuple[float, float, float, float] | None]:
    """One line per frame: x,y,w,h (comma, space or tab). Empty, nan, or w/h <= 0 -> None (drone absent)."""
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            out.append(None)  # blank line = drone absent, keeps the frame index
            continue
        parts = [p for p in re.split(r"[,\s;]+", ln.strip()) if p]
        try:
            x, y, w, h = (float(p) for p in parts[:4])
        except ValueError:
            out.append(None)
            continue
        out.append(None if any(v != v for v in (x, y, w, h)) or w <= 0 or h <= 0 else (x, y, w, h))
    return out


def mot_lines(boxes) -> list[str]:
    """Per-frame boxes (x,y,w,h | None) -> MOT 9-column lines, 1-based frames, id 1, class drone."""
    return [f"{i},1,{b[0]:.2f},{b[1]:.2f},{b[2]:.2f},{b[3]:.2f},1,1,1"
            for i, b in enumerate(boxes, start=1) if b is not None]


def halmstad_pairs(tree_paths_sizes: list[tuple[str, int]], modality: str = "V") -> dict[str, dict]:
    """Group repo tree entries into {seq: {'video': (path,size), 'labels': (path,size)}} for DRONE sequences."""
    seqs: dict[str, dict] = {}
    for path, size in tree_paths_sizes:
        m = HALMSTAD_RE.match(path)
        if not m or m.group(1) != modality:
            continue
        key = "labels" if m.group(3).endswith(".mat") else "video"
        seqs.setdefault(m.group(2), {})[key] = (path, size)
    return {k: v for k, v in sorted(seqs.items()) if "video" in v and "labels" in v}


# ---------- Halmstad ----------
def _http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "primesol-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "primesol-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def fetch_halmstad(out: Path, yes: bool, limit: int, modality: str):
    tree = _http_json(f"https://api.github.com/repos/{HALMSTAD_REPO}/git/trees/HEAD?recursive=1")["tree"]
    seqs = halmstad_pairs([(t["path"], t.get("size", 0)) for t in tree if t["type"] == "blob"], modality)
    names = list(seqs)[:limit] if limit else list(seqs)
    total = sum(s["video"][1] + s["labels"][1] for n in names for s in [seqs[n]])
    print(f"halmstad ({modality}): {len(names)} drone sequences, {total / 1e6:.1f} MB, licence CC0-1.0")
    if not yes:
        print("dry run: add --yes to download. First sequences:", ", ".join(names[:5]))
        return
    try:
        from mcos_decoder import load_groundtruth
    except ImportError:
        sys.exit("Labels are MATLAB groundTruth objects: pip install mcos-decoder")
    tmp = out / "_download"
    for n in names:
        d = out / "halmstad" / n
        base = f"https://raw.githubusercontent.com/{HALMSTAD_REPO}/HEAD/"
        _download(base + seqs[n]["video"][0], tmp / f"{n}.mp4")
        _download(base + seqs[n]["labels"][0], tmp / f"{n}.mat")
        boxes = [None if b is None else tuple(b) for b in load_groundtruth(str(tmp / f"{n}.mat"))]
        (d / "gt").mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp / f"{n}.mp4"), d / "video.mp4")
        (d / "gt" / "gt.txt").write_text("\n".join(mot_lines(boxes)) + "\n")
        print("ok", n, f"{sum(b is not None for b in boxes)} labelled frames")
    shutil.rmtree(tmp, ignore_errors=True)


# ---------- DUT Anti-UAV tracking (manual download) ----------
def convert_dut(src: Path, out: Path, yes: bool, limit: int, fps: float = 30.0):
    """Convert a manually downloaded DUT tracking folder.

    Expected: <src>/img/<seq>/*.jpg and <src>/gt/<seq>.txt (or <src>/gt/<seq>/*.txt), one `x,y,w,h` line per frame.
    Download from the README of github.com/wangdongdut/DUT-Anti-UAV (Google Drive `img` and `gt`).
    """
    img_root = src / "img" if (src / "img").is_dir() else src
    gt_root = src / "gt"
    seqs = sorted(d for d in img_root.iterdir() if d.is_dir() and any(f.suffix.lower() in IMG_EXT for f in d.iterdir()))
    if limit:
        seqs = seqs[:limit]
    print(f"dut: {len(seqs)} sequences found in {src.name}, licence Apache-2.0")
    if not yes:
        print("dry run: add --yes to convert.", ", ".join(s.name for s in seqs[:5]))
        return
    import cv2

    for s in seqs:
        gt_file = next((g for g in (gt_root / f"{s.name}.txt", gt_root / s.name / "groundtruth_rect.txt",
                                    gt_root / s.name / "gt.txt") if g.exists()), None)
        if gt_file is None:
            print("skip (no gt):", s.name)
            continue
        frames = sorted(f for f in s.iterdir() if f.suffix.lower() in IMG_EXT)
        first = cv2.imread(str(frames[0]))
        h, w = first.shape[:2]
        d = out / "dut" / s.name
        (d / "gt").mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            im = cv2.imread(str(f))
            vw.write(im if im is not None and im.shape[:2] == (h, w) else first)
        vw.release()
        boxes = parse_box_lines(gt_file.read_text())[: len(frames)]
        (d / "gt" / "gt.txt").write_text("\n".join(mot_lines(boxes)) + "\n")
        print("ok", s.name, f"{len(frames)} frames, {sum(b is not None for b in boxes)} labelled")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=["halmstad", "dut"], required=True)
    ap.add_argument("--out", default="data/real_bench")
    ap.add_argument("--yes", action="store_true", help="really download/convert (default is a dry run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit dry run (this is the default)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sequences")
    ap.add_argument("--modality", choices=["V", "IR"], default="V", help="halmstad: visible or infrared")
    ap.add_argument("--from-dir", default=None, help="dut: folder with the manually downloaded img/ and gt/")
    a = ap.parse_args(argv)
    yes = a.yes and not a.dry_run
    out = Path(a.out)
    if a.set == "halmstad":
        fetch_halmstad(out, yes, a.limit, a.modality)
    else:
        if not a.from_dir:
            sys.exit("DUT Anti-UAV is only on Google Drive / Baidu (README of wangdongdut/DUT-Anti-UAV). "
                     "Download img + gt by hand, then pass --from-dir <folder>.")
        convert_dut(Path(a.from_dir), out, yes, a.limit)


if __name__ == "__main__":
    main()
