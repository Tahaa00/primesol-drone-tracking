"""Make labeled RGB and false-color contact sheets from proof renders."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def make_sheet(folder, pattern, cols, tile, output):
    suffix = f"_{pattern}"
    renders = {
        path.stem[:-len(suffix)]: path
        for path in sorted(folder.glob(f"*{suffix}.*"))
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
    }
    manifest = folder / "world_manifest.json"
    order = []
    if manifest.is_file():
        order = list(json.loads(manifest.read_text(encoding="utf-8"))["cameras"])
    spots = [spot for spot in dict.fromkeys([*order, *renders]) if spot in renders]
    if not spots:
        return False

    width, height = tile
    cols = min(cols, len(spots))
    rows = (len(spots) + cols - 1) // cols
    grid = np.full((rows * height, cols * width, 3), 20, dtype=np.uint8)
    font = ImageFont.load_default(size=min(20, max(10, height // 16)))
    for index, spot in enumerate(spots):
        with Image.open(renders[spot]) as source:
            resample = Image.Resampling.NEAREST if pattern == "id_vis" else Image.Resampling.LANCZOS
            image = ImageOps.pad(source.convert("RGB"), tile, method=resample, color=(20, 20, 20))
        draw = ImageDraw.Draw(image)
        _, _, right, bottom = draw.textbbox((0, 0), spot, font=font, anchor="lt")
        draw.rectangle((6, 6, right + 18, bottom + 18), fill=(24, 26, 29))
        draw.text((12, 12), spot, font=font, anchor="lt", fill="white")
        row, col = divmod(index, cols)
        grid[row * height:(row + 1) * height, col * width:(col + 1) * width] = np.asarray(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(output, quality=94, subsampling=0)
    print(output)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pattern", choices=("rgb", "id_vis"))
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--tile", default="640x360")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        width, height = map(int, args.tile.lower().split("x"))
    except ValueError:
        parser.error("--tile must be WIDTHxHEIGHT")
    if min(args.cols, width, height) < 1:
        parser.error("--cols and tile dimensions must be positive")

    outputs = {"rgb": "contact.jpg", "id_vis": "contact_id.jpg"}
    patterns = (args.pattern,) if args.pattern else tuple(outputs)
    written = []
    for pattern in patterns:
        output = args.folder / outputs[pattern]
        if args.out is not None:
            output = args.out
            if args.pattern is None and pattern == "id_vis":
                output = output.with_stem(f"{output.stem}_id")
        written.append(make_sheet(args.folder, pattern, args.cols, (width, height), output))
    if not any(written):
        parser.error(f"no matching proof renders in {args.folder}")


if __name__ == "__main__":
    main()
