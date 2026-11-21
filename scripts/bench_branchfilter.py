"""Measure temporal patch preparation and complete CNN scoring on CPU."""
import argparse
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.branchfilter import BranchFilter, make_patches


def time_call(function, iterations, warmup):
    for _ in range(warmup):
        function()
    start = perf_counter()
    for _ in range(iterations):
        function()
    return (perf_counter() - start) * 1000 / iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="CNN ONNX model")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--box-sides", type=float, nargs="+", default=[32, 64, 96, 128],
                        help="Box max sides in pixels (context is twice this before rounding)")
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0 or any(s <= 0 or not np.isfinite(s) for s in args.box_sides):
        parser.error("iterations/box-sides must be positive and warmup nonnegative")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7)
    current = rng.integers(0, 256, (1080, 1920), np.uint8)
    frames = [cv2.warpAffine(current, np.float32([[1, 0, dx], [0, 1, dy]]),
                             (1920, 1080), borderMode=cv2.BORDER_REFLECT_101)
              for dx, dy in ((14, -8), (7, -4))] + [current]
    # Interior windows with repeated box sizes, identical across before/after runs.
    centers = rng.integers((300, 300), (1620, 780), size=(16, 2))
    half_sizes = np.resize(args.box_sides, 16)[:, None] / 2
    boxes = np.column_stack((centers - half_sizes, centers + half_sizes))
    runner = BranchFilter(args.model)
    print(f"CPU {platform.machine()} | {platform.platform()} | Python {platform.python_version()}")
    print(f"1920x1080 uint8 texture; box sides {args.box_sides}; OpenCV threads=1; "
          f"iterations={args.iterations}; warmup={args.warmup}")
    print(f"model={args.model.name}; all timings mean ms/call (score includes patches)")
    print("N  patches_1f  patches_3f  score_1f  score_3f  patches_3f_ms/box")
    for count in (1, 2, 4, 8, 16):
        subset = boxes[:count]
        timings = [time_call(lambda stack=stack, fn=fn: fn(stack, subset),
                             args.iterations, args.warmup)
                   for fn in (make_patches, runner.score)
                   for stack in ([current], frames)]
        print(f"{count:2d} " + " ".join(f"{value:10.4f}" for value in timings)
              + f" {timings[1] / count:17.4f}")
    print(f"score backend: {runner.backend}")


if __name__ == "__main__":
    main()
