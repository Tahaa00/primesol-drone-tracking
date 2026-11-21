#!/usr/bin/env python3
"""Mine Fara train/val independently. No practice-video input is accepted here."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.branchfilter import make_patches, window_side


def box_iou(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:])
                              - np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-9)


def read_labels(path, shape):
    if not path.is_file():
        raise ValueError(f"Missing label (empty images need empty labels): {path.name}")
    boxes = []
    height, width = shape
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if cls != 0:
            raise ValueError("Expected class 0 only")
        box = np.array([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        if np.all(box[2:] > box[:2]):
            boxes.append(box)
    return np.array(boxes, np.float32).reshape(-1, 4)


def group_manifest(root):
    report = root / "split_report.json"
    if not report.is_file():
        raise ValueError("split_report.json is required to audit recording isolation")
    data = json.loads(report.read_text())
    mapping = {}
    for group, info in data["groups"].items():
        for member in info["members"]:
            stem = member["output_stem"]
            if stem in mapping:
                raise ValueError(f"Duplicate manifest image: {stem}")
            mapping[stem] = (group, info["split"], info.get("family", ""))
    return mapping


def sequence_index(paths, mapping):
    numbered = {}
    parsed = {}
    for path in paths:
        group, _, family = mapping[path.stem]
        match = re.match(r"^(.+)_frame_(\d+)$", path.stem)
        if match is None and family == "video":
            match = re.match(r"^(.+)_(\d+)$", path.stem)
        if match:
            prefix, number = match[1], int(match[2])
            key = (group, prefix)
            numbered.setdefault(key, {})[number] = path
            parsed[path] = (key, number)
    stacks = {}
    for path, (key, number) in parsed.items():
        history = [path]
        for _ in range(2):
            previous = next((n for n in range(number - 1, number - 4, -1)
                             if n in numbered[key]), None)
            if previous is None:
                break
            history.insert(0, numbered[key][previous])
            number = previous
        if len(history) > 1:
            stacks[path] = [history[0]] * (3-len(history)) + history
    return stacks


@lru_cache(maxsize=12)
def gray_image(path):
    frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError(f"Cannot decode {path.name}")
    return frame


def prediction_cache(paths, split, args):
    import torch
    from ultralytics import YOLO
    weight_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    metadata = {"weights_sha256": weight_hash, "imgsz": 832, "conf": args.det_conf, "class": 0}
    cache_path = args.out / f"yolo_preds_{split}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("metadata") != metadata:
        cache = {"metadata": metadata, "predictions": {}, "signatures": {}}
    predictions = cache["predictions"]
    signatures = cache.setdefault("signatures", {})
    def signature(p):
        stat = p.stat()
        return [stat.st_size, stat.st_mtime_ns]
    missing = [p for p in paths if p.name not in predictions or signatures.get(p.name) != signature(p)]
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "0" if torch.cuda.is_available() else "cpu"
    if missing:
        model = YOLO(str(args.weights))
        for start in range(0, len(missing), args.det_batch):
            batch = missing[start:start+args.det_batch]
            results = model.predict([str(p) for p in batch], conf=args.det_conf, imgsz=832,
                                    device=device, classes=[0], verbose=False)
            for p, result in zip(batch, results):
                predictions[p.name] = np.column_stack((result.boxes.xyxy.cpu().numpy(),
                                                      result.boxes.conf.cpu().numpy())).tolist()
                signatures[p.name] = signature(p)
            # Write periodically and atomically, so interrupted mining can resume.
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(cache))
            temporary.replace(cache_path)
            if start % (10 * args.det_batch) == 0:
                print(f"{split}: YOLO {min(start+len(batch),len(missing))}/{len(missing)} on {device}", flush=True)
    return predictions


def jitter_box(box, rng):
    wh = box[2:] - box[:2]
    window_side = np.clip(2 * max(wh), 32, 512)
    center = (box[:2] + box[2:]) / 2 + rng.uniform(-.15, .15, 2) * window_side
    # Jitter the unrounded context side; make_patches quantizes only afterwards.
    # Encode it as a square box with half that side (runtime adds 2x context).
    wh = np.full(2, window_side * rng.uniform(.8, 1.3) / 2)
    return np.r_[center - wh/2, center + wh/2]


def random_boxes(gray, gt, sizes, count, kind, rng):
    """Sample by local Laplacian variance; reject GT overlap of the whole crop."""
    height, width = gray.shape
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    mean = cv2.boxFilter(lap, -1, (15, 15))
    variance = cv2.boxFilter(lap * lap, -1, (15, 15)) - mean * mean
    low, high = np.quantile(variance, [.3, .7])
    mask = variance >= high if kind == "texture" else variance <= low
    # Downsample candidate centres to bound memory and sampling work.
    ys, xs = np.where(mask[::4, ::4])
    result = []
    for _ in range(max(100, count * 40)):
        if len(result) >= count or not len(xs):
            break
        j = int(rng.integers(len(xs)))
        center = np.array([xs[j] * 4, ys[j] * 4], float)
        wh = sizes[int(rng.integers(len(sizes)))]
        box = np.r_[center-wh/2, center+wh/2]
        side = window_side(box)
        window = np.r_[center-side/2, center+side/2]
        if len(gt) and np.any(box_iou([window], gt) > 0):
            continue
        result.append(box)
    return result


def save_crops(split, paths, boxes, metadata, stacks, args):
    """Crop an ordered selection and retain all its labels/provenance verbatim."""
    scratch = args.out / f".{split}_patches.npy"
    X = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.uint8,
                                shape=(len(paths), 64, 64, 3))
    try:
        by_image = {}
        for index, path in enumerate(paths):
            by_image.setdefault(path, []).append(index)
        for path, indices in by_image.items():
            frames = [gray_image(p) for p in stacks.get(path, [path]*3)]
            for start in range(0, len(indices), 128):
                batch = indices[start:start+128]
                X[batch] = make_patches(frames, boxes[batch])
        np.savez_compressed(args.out / f"{split}.npz", X=X, **metadata)
    finally:
        del X
        scratch.unlink(missing_ok=True)


def recrop_split(split, all_paths, mapping, args):
    """Reuse src/box and every non-X array, without mining or running YOLO."""
    with np.load(args.recrop_from / f"{split}.npz", allow_pickle=False) as old:
        required = {"box", "src", "y", "is_seq", "group", "size", "neg_type"}
        if not required.issubset(old.files):
            raise ValueError("Recrop needs an old run containing box and src; rerun mining once")
        metadata = {key:old[key] for key in old.files if key != "X"}
    boxes, sources = metadata["box"], metadata["src"]
    if boxes.shape != (len(sources), 4) or boxes.dtype != np.float32 or not np.isfinite(boxes).all():
        raise ValueError("Recrop box must be finite float32 (N,4)")
    allowed = {p.relative_to(args.data).as_posix():p for p in all_paths}
    if any(str(src) not in allowed for src in sources):
        raise ValueError("Recrop sources must belong to this manifest split and data root")
    paths = [allowed[str(src)] for src in sources]
    if not np.array_equal(metadata["group"], [mapping[p.stem][0] for p in paths]):
        raise ValueError("Recrop recording groups do not match the split manifest")
    save_crops(split, paths, boxes, metadata, sequence_index(all_paths, mapping), args)
    cache = args.recrop_from / f"yolo_preds_{split}.json"
    destination = args.out / cache.name
    if cache.is_file() and cache.resolve() != destination.resolve():
        shutil.copyfile(cache, destination)


def build_split(split, all_paths, mapping, args, rng):
    paths = all_paths
    if args.limit and len(paths) > args.limit:
        indices = rng.choice(len(paths), args.limit, replace=False)
        paths = sorted(paths[i] for i in indices)
    stacks = sequence_index(all_paths, mapping)
    preds = prediction_cache(paths, split, args)
    labels = {}
    sizes = []
    for path in paths:
        gray = gray_image(path)
        gt = read_labels(args.data / "labels" / split / (path.stem + ".txt"), gray.shape)
        labels[path] = gt
        sizes.extend((gt[:, 2:] - gt[:, :2]).tolist())
    sizes = np.array(sizes if sizes else [[12, 12]], np.float32)
    records = []
    for image_index, path in enumerate(paths):
        gray = gray_image(path)
        gt = labels[path]
        valid = gt[np.min(gt[:, 2:] - gt[:, :2], axis=1) >= 4]
        positive_boxes = []
        source_sizes = []
        for box in valid:
            positive_boxes.extend([box] + [jitter_box(box, rng) for _ in range(args.jitters)])
            source_sizes.extend([float(max(box[2:]-box[:2]))] * (1+args.jitters))
        candidates = np.asarray(preds[path.name], np.float32).reshape(-1, 5)
        hard = candidates
        if len(gt) and len(candidates):
            centers = (candidates[:, :2] + candidates[:, 2:4])/2
            inside = ((centers[:, None] >= gt[None, :, :2]) &
                      (centers[:, None] <= gt[None, :, 2:])).all(2).any(1)
            hard = candidates[(box_iou(candidates[:, :4], gt).max(1) < .1) & ~inside]
        # Keep every eligible hard candidate until global ratio selection.
        target = 3 * len(positive_boxes) if len(positive_boxes) else 12
        hard_boxes = [row[:4] for row in hard]
        remaining = max(0, target - len(hard_boxes))
        flat_count = max(1, int(round(remaining * .15))) if remaining else 0
        textures = random_boxes(gray, gt, sizes, remaining-flat_count, "texture", rng) if remaining > flat_count else []
        flats = random_boxes(gray, gt, sizes, flat_count, "flat", rng) if flat_count else []
        boxes = positive_boxes + hard_boxes + textures + flats
        kinds = ["positive"] * len(positive_boxes) + ["hard"] * len(hard_boxes) + ["texture"] * len(textures) + ["flat"] * len(flats)
        source_sizes += [float(max(np.asarray(b)[2:]-np.asarray(b)[:2])) for b in boxes[len(positive_boxes):]]
        frame_paths = stacks.get(path, [path]*3)
        group = mapping[path.stem][0]
        for box, kind, size in zip(boxes, kinds, source_sizes):
            records.append((path, box, int(kind == "positive"), len(set(frame_paths)) > 1,
                            group, size, kind))
        if image_index % 50 == 0:
            print(f"{split}: patches {image_index+1}/{len(paths)}, candidates={len(records)}", flush=True)
    positive = [i for i,r in enumerate(records) if r[2]]
    hard = [i for i,r in enumerate(records) if r[6] == "hard"]
    other = [i for i,r in enumerate(records) if not r[2] and r[6] != "hard"]
    target = min(3*len(positive), len(hard)+len(other)) if positive else len(hard)+len(other)
    # Keep >=40% hard if available, without discarding diverse texture/flat samples.
    nhard = min(len(hard), max(int(np.ceil(.4*target)), target-len(other)))
    chosen = positive + (rng.choice(hard, nhard, replace=False).tolist() if nhard else [])
    nother = min(target-nhard, len(other))
    chosen += rng.choice(other, nother, replace=False).tolist() if nother else []
    rng.shuffle(chosen)
    selected = [records[i] for i in chosen]
    if not selected:
        raise ValueError(f"No patches in {split}")
    paths_selected, boxes, y, is_seq, group, size, kind = zip(*selected)
    boxes = np.asarray(boxes, np.float32)
    save_crops(split, paths_selected, boxes,
               dict(box=boxes, src=np.array([p.relative_to(args.data).as_posix() for p in paths_selected]),
                    y=np.array(y, np.uint8), is_seq=np.array(is_seq, bool), group=np.array(group),
                    size=np.array(size, np.float32), neg_type=np.array(kind)), stacks, args)
    return {"images": len(paths), "patches": len(selected), "positives": int(sum(y)),
            "negatives": len(y)-int(sum(y)), "neg_type": dict(Counter(kind)),
            "sequence_patches": int(sum(is_seq)), "groups": sorted(set(group)),
            "eligible_hard_candidates": len(hard),
            "hard_target_available": len(hard) >= int(np.ceil(.4*target)),
            "hard_fraction_of_negatives": sum(k == "hard" for k in kind)/max(1,len(y)-sum(y))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path.home() / "projects" / "fara_dataset"
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("FARA_YOLO_DATA", base / "fara_yolo_1280")))
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("FARA_YOLO_WEIGHTS", base / "runs/v8s_mac/weights/best.pt")))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recrop-from", type=Path,
                        help="Old output with src/box: reuse selection/metadata, recompute only X; ignores mining options")
    parser.add_argument("--limit", type=int, default=0, help="Maximum source images PER split, seeded random sample")
    parser.add_argument("--jitters", type=int, choices=[2,3,4], default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--det-batch", type=int, default=8)
    parser.add_argument("--det-conf", type=float, default=0.01)
    args = parser.parse_args()
    if args.limit < 0 or args.det_batch < 1:
        parser.error("limit must be >=0 and det-batch >=1")
    args.out.mkdir(parents=True, exist_ok=True)
    mapping = group_manifest(args.data)
    split_paths = {}
    for split in ("train", "val"):
        paths = sorted(p for p in (args.data / "images" / split).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        for p in paths:
            if p.stem not in mapping or mapping[p.stem][1] != split:
                raise ValueError(f"Split manifest mismatch: {p.name}")
        split_paths[split] = paths
    groups = [{mapping[p.stem][0] for p in split_paths[s]} for s in ("train", "val")]
    if groups[0] & groups[1]:
        raise ValueError("Recording groups overlap between train and val")
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    manifest_hash = hashlib.sha256((args.data/"split_report.json").read_bytes()).hexdigest()
    if args.recrop_from:
        stats = json.loads((args.recrop_from / "stats.json").read_text())
        if stats.get("split_report_sha256") != manifest_hash:
            raise ValueError("Recrop split manifest differs from the old run")
        for split, paths in split_paths.items():
            recrop_split(split, paths, mapping, args)
        stats.update(recrop_seconds=time.perf_counter()-start, recropped=True)
    else:
        stats = {split: build_split(split, paths, mapping, args, rng) for split, paths in split_paths.items()}
        stats.update(seed=args.seed, limit_per_split=args.limit, seconds=time.perf_counter()-start,
                     threshold_source="Fara val only; practice videos excluded", jitters=args.jitters,
                     split_report_sha256=manifest_hash)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps({s:{k:v for k,v in stats[s].items() if k != "groups"} for s in ("train","val")}, indent=2))


if __name__ == "__main__":
    main()
