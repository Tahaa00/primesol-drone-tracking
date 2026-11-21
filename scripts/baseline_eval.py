"""Evaluate YOLO tracking or score saved MOT predictions over practice video folders."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.evaluation import run_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights")
    source.add_argument("--score-dir", help="Root with <sequence>/detection.txt or legacy <sequence>.txt predictions")
    parser.add_argument("--videos", required=True)
    parser.add_argument("--tracker", default="configs/bytetrack_drone.yaml")
    parser.add_argument("--out", help="Report directory. In inference mode, also redirects per-sequence detection.txt files here.")
    parser.add_argument("--imgsz", type=int, default=832)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--save-video", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.iou <= 1 or not 0 <= args.conf <= 1 or args.imgsz <= 0:
        parser.error("iou/conf must be in [0, 1] and imgsz must be positive")
    run_baseline(args)


if __name__ == "__main__":
    main()
