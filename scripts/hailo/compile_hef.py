#!/usr/bin/env python3
"""Compile a static, one-class YOLOv8s ONNX with DFC 3.34 on x86 Linux.

DFC is installed separately. NMS uses the SDK default engine; this does not
guarantee on-chip execution (the official YOLOv8s recipe uses CPU NMS).
"""

import argparse
import getpass
import os
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import re
import time


LOG = logging.getLogger("compile_hef")
MODEL_NAME = "yolov8s_drone"
END_NODES = [
    f"/model.22/cv{branch}.{scale}/cv{branch}.{scale}.2/Conv"
    for scale in range(3)
    for branch in (2, 3)
]


@contextmanager
def timed(label):
    start = time.perf_counter()
    LOG.info("Starting %s", label)
    try:
        yield
    finally:
        LOG.info("%s: %.2f seconds", label, time.perf_counter() - start)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--calib-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hw-arch", default="hailo8", choices=["hailo8"])
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--score-thr", type=float, default=0.05)
    parser.add_argument("--iou-thr", type=float, default=0.6)
    parser.add_argument("--max-det", type=int, default=50)
    parser.add_argument("--calib-size", type=int, default=500)
    parser.add_argument("--opt-level", type=int, choices=range(5), default=2)
    parser.add_argument("--compression", type=int, choices=[0], default=0)
    parser.add_argument("--fast-compile", action="store_true",
                        help="Skip compiler_optimization_level=max")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only translate, save parsed HAR/HN, and print HN outputs")
    args = parser.parse_args()
    if not args.onnx.is_file():
        parser.error("--onnx must be an existing file")
    if any(v <= 0 or v % 32 for v in (args.height, args.width)):
        parser.error("--height and --width must be positive multiples of 32")
    if args.max_det <= 0 or args.calib_size <= 0:
        parser.error("--max-det and --calib-size must be positive")
    if not (0 <= args.score_thr <= 1 and 0 <= args.iou_thr <= 1):
        parser.error("score and IoU thresholds must be in [0, 1]")
    if not args.dry_run and (args.calib_dir is None or not args.calib_dir.is_dir()):
        parser.error("--calib-dir must be an existing directory unless --dry-run")
    return args


def output_heads(hn):
    """Resolve output wrappers to their producing HN layers, never ONNX names."""
    layers = hn["layers"]
    wrappers = [(name, layer) for name, layer in layers.items()
                if layer.get("type") == "output_layer"]
    # Some HN exports list the producing layers directly in net_params.
    outputs = wrappers or [(name, layers[name]) for name in
                           hn.get("net_params", {}).get("output_layers_order", [])]
    heads = {}
    print("Translated HN outputs (NHWC):", flush=True)
    for name, layer in outputs:
        parents = layer.get("input", []) if layer.get("type") == "output_layer" else [name]
        print(f"  {name}: shapes={layer.get('output_shapes', [])}; sources={parents}",
              flush=True)
        if len(parents) != 1 or parents[0] not in layers:
            raise ValueError(f"Cannot resolve output {name} to one producing layer")
        producer = parents[0]
        shapes = layers[producer].get("output_shapes", [])
        print(f"    {producer}: shapes={shapes}", flush=True)
        if len(shapes) != 1 or len(shapes[0]) != 4:
            raise ValueError(f"Expected one NHWC output shape for {producer}, got {shapes}")
        if producer in heads:
            raise ValueError(f"Duplicate output producer: {producer}")
        heads[producer] = tuple(shapes[0])
    if not heads:
        raise ValueError("HN contains no identifiable output layers")
    return heads


def local_name(name):
    """ALLS and Model Zoo NMS JSON use unscoped HN layer identifiers."""
    name = name.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"Unsupported model-script layer identifier: {name!r}")
    return name


def make_nms_config(heads, args):
    if len(heads) != 6:
        raise ValueError(f"Expected exactly six head outputs, found {len(heads)}")
    decoders = []
    for stride in (8, 16, 32):
        pair = {}
        for kind, channels in (("reg", 64), ("cls", 1)):
            expected = (args.height // stride, args.width // stride, channels)
            matches = [name for name, shape in heads.items()
                       if shape[0] in (1, -1, None) and shape[1:] == expected]
            if len(matches) != 1:
                raise ValueError(f"Stride {stride} {kind}: expected one NHWC (*, {expected}), "
                                 f"found {matches}")
            pair[kind] = local_name(matches[0])
        decoders.append({"name": f"bbox_decoder{pair['reg'].removeprefix('conv')}",
                         "stride": stride, "reg_layer": pair["reg"],
                         "cls_layer": pair["cls"]})
    names = [d[key] for d in decoders for key in ("reg_layer", "cls_layer")]
    if len(set(names)) != 6:
        raise ValueError("HN layer names are ambiguous after removing network scope")
    return {"nms_scores_th": args.score_thr, "nms_iou_th": args.iou_thr,
            "image_dims": [args.height, args.width],
            "max_proposals_per_class": args.max_det, "classes": 1,
            "regression_length": 16, "background_removal": False,
            "background_removal_index": 0, "bbox_decoders": decoders}


def make_model_script(config, config_path, args, *, calib_count):
    # Positional JSON path follows Hailo's published ALLS syntax; engine is omitted
    # deliberately. Do not silently retry with engine=cpu if DFC rejects this.
    if calib_count <= 0:
        raise ValueError("Calibration requires at least one image")
    lines = [
        "normalization1 = normalization([0.0,0.0,0.0],[255.0,255.0,255.0],input_layer1)",
        f"model_optimization_flavor(optimization_level={args.opt_level}, "
        f"compression_level={args.compression})",
        f"model_optimization_config(calibration, batch_size=1, calibset_size={calib_count})",
    ]
    lines.extend(f"change_output_activation({decoder['cls_layer']}, sigmoid)"
                 for decoder in config["bbox_decoders"])
    # Custom few-class YOLO heads can lose confidence after quantization.
    # Preserve the complete sigmoid probability domain (Hailo's published
    # few-class workaround); never apply this range to regression logits.
    class_heads = ", ".join(decoder["cls_layer"] for decoder in config["bbox_decoders"])
    lines.append(f"quantization_param([{class_heads}], force_range_out=[0.0, 1.0])")
    lines.append(f"nms_postprocess({json.dumps(str(config_path))}, meta_arch=yolov8)")
    if not args.fast_compile:
        lines.append("performance_param(compiler_optimization_level=max)")
    return "\n".join(lines) + "\n"


def calibration_array(directory, count, height, width):
    import cv2
    import numpy as np

    paths = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})[:count]
    if not paths:
        raise ValueError("No JPG/JPEG calibration images found")
    if len(paths) < count:
        LOG.warning("Requested %d calibration images; using all %d available", count, len(paths))
    # uint8 avoids a ~3.3 GiB float32 allocation at the default size. Do not
    # divide by 255 here: the normalization layer performs that on the device.
    data = np.empty((len(paths), height, width, 3), dtype=np.uint8)
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode calibration image: {path}")
        source_h, source_w = image.shape[:2]
        ratio = min(height / source_h, width / source_w)
        resized_w = max(1, min(width, round(source_w * ratio)))
        resized_h = max(1, min(height, round(source_h * ratio)))
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        # Ultralytics centered letterbox rounding, including odd padding totals.
        top = round((height - resized_h) / 2 - 0.1)
        left = round((width - resized_w) / 2 - 0.1)
        data[index].fill(114)
        data[index, top:top + resized_h, left:left + resized_w] = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB)
    LOG.info("Calibration: shape=%s dtype=%s bytes=%d (RGB, 0..255)",
             data.shape, data.dtype, data.nbytes)
    return data


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    # Minimal Colab runtimes omit USER, which DFC requires during allocation.
    os.environ.setdefault("USER", getpass.getuser())
    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as exc:
        raise SystemExit("Install the DFC 3.34 wheel in an x86 Linux Python 3.10 venv "
                         "(see scripts/hailo/README.md).") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"{MODEL_NAME}_{args.height}x{args.width}"
    runner = ClientRunner(hw_arch=args.hw_arch)
    with timed("ONNX translation"):
        runner.translate_onnx_model(
            str(args.onnx.resolve()), MODEL_NAME, start_node_names=["images"],
            end_node_names=END_NODES,
            net_input_shapes={"images": [1, 3, args.height, args.width]})
    with timed("Save parsed HAR and HN"):
        runner.save_har(f"{stem}_parsed.har")
        hn = runner.get_hn_dict()
        Path(f"{stem}_hn.json").write_text(json.dumps(hn, indent=2) + "\n")
    # Print all raw outputs first, even if resolution/detection subsequently fails.
    for name, layer in hn["layers"].items():
        if layer.get("type") == "output_layer":
            LOG.info("HN output %s: shapes=%s inputs=%s", name,
                     layer.get("output_shapes"), layer.get("input"))
    if args.dry_run:
        output_heads(hn)
        LOG.info("Dry run complete; no model script, calibration, optimization or compilation")
        return
    try:
        heads = output_heads(hn)
        config = make_nms_config(heads, args)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot unambiguously identify detection heads: {exc}. "
                         "Inspect the printed HN outputs and saved *_hn.json; "
                         "expected three NHWC reg/cls pairs with 64/1 channels.") from exc
    with timed("Prepare calibration"):
        calib_np = calibration_array(args.calib_dir, args.calib_size, args.height, args.width)
    with timed("Generate and load model script"):
        config_path = Path(f"{stem}_nms.json").resolve()
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        script = make_model_script(config, config_path, args, calib_count=len(calib_np))
        Path(f"{stem}.alls").write_text(script)
        print("Final model script:\n" + script, flush=True)
        LOG.warning("NMS engine is SDK default; on-chip execution is NOT verified. "
                    "Official Model Zoo YOLOv8s uses engine=cpu.")
        runner.load_model_script(script)
    with timed("Optimize and quantize"):
        runner.optimize(calib_np)
    del calib_np
    with timed("Save quantized HAR"):
        runner.save_har(f"{stem}_quantized.har")
    with timed("Compile HEF"):
        hef = runner.compile()
    with timed("Write HEF"):
        destination = Path(f"{stem}.hef")
        destination.write_bytes(hef)
    LOG.info("Wrote %s", destination)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error
