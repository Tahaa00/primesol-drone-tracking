"""Render village RGB and object-index proof images in Blender 5.2.

RGB uses EEVEE. ID maps use Cycles' unfiltered Object Index pass with one
sample and a 0.5 alpha threshold. A compositor writes full-float EXR data,
which is validated against the manifest and encoded as integer 16-bit PNG.
Blender loads the input blend before this script runs, so VRAM monitoring
starts before render setup and includes any memory already used to load it.
"""

import argparse
import importlib
import json
import struct
import subprocess
import sys
import threading
import time
import uuid
import zlib
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def relink_assets(old_root, new_root):
    """Replace an asset-root prefix in external image paths."""
    if not old_root:
        return
    old = str(old_root).replace("\\", "/").rstrip("/") + "/"
    for image in bpy.data.images:
        if not image.filepath or image.packed_file:
            continue
        path = bpy.path.abspath(image.filepath, library=image.library)
        path = path.replace("\\", "/")
        windows_path = (len(old) > 1 and old[1] == ":") or old.startswith("//")
        if (path.casefold().startswith(old.casefold()) if windows_path else path.startswith(old)):
            image.filepath = str(Path(new_root) / path[len(old):])


def apply_environment(scene, args, manifest):
    old_root = manifest.get("assets_root")
    if args.assets or not old_root or not Path(old_root).is_dir():
        root = common.asset_root(args.assets)
        relink_assets(old_root, root)
    else:
        root = Path(old_root)
    common.set_assets(root)
    try:
        environment = importlib.import_module("environment")
    except ImportError:
        return
    overrides = environment.parse_set(args.set)
    args.environment = environment
    args.overrides = overrides
    # Relative sun keys need the spot's camera, so the loop re-applies per spot.
    params = environment.resolve(args.preset, **overrides)
    args.per_spot_env = (params["sun_rel_azimuth_deg"] is not None
                         or params["sun_rel_elevation_deg"] is not None)
    environment.apply_environment(scene, args.preset,
                                  camera=scene.camera if args.per_spot_env else None, **overrides)


class VramMonitor:
    def __init__(self):
        self.baseline = self.peak = None
        self.gpu_name = None
        self.stop = threading.Event()
        self.thread = None

    @staticmethod
    def query(fields):
        try:
            return subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).splitlines()
        except (OSError, subprocess.SubprocessError):
            return []

    def memory(self):
        readings = [int(row.strip()) for row in self.query("memory.used")
                    if row.strip().isdigit()]
        return sum(readings) if readings else None

    def poll(self):
        while not self.stop.wait(0.5):
            used = self.memory()
            if used is not None:
                self.peak = max(self.peak, used)

    def __enter__(self):
        self.baseline = self.peak = self.memory()
        self.gpu_name = ", ".join(row.strip() for row in self.query("name")) or None
        if self.baseline is not None:
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()


def write_png(path, pixels, depth, color_type):
    """Write top-down grayscale or RGB PNG without Pillow in Blender."""
    height, width = pixels.shape[:2]

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    rows = b"".join(b"\x00" + row.tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def id_palette():
    ids = np.arange(65536, dtype=np.uint32)
    hashed = ids * np.uint32(0x9E3779B1)
    colors = np.column_stack([80 + ((hashed >> shift) & 0xff) % 176
                              for shift in (0, 8, 16)]).astype(np.uint8)
    colors[0] = 0
    return colors


def read_index_exr(path):
    """Decode the single-channel, uncompressed scanline EXR we write."""
    def read_string(stream):
        value = bytearray()
        while byte := stream.read(1):
            if byte == b"\x00":
                return bytes(value)
            value.extend(byte)
        raise EOFError(f"Truncated Object Index EXR header: {path}")

    with path.open("rb") as stream:
        if struct.unpack("<II", stream.read(8)) != (20000630, 2):
            raise ValueError(f"Expected a single-part scanline Object Index EXR: {path}")
        attributes = {}
        while name := read_string(stream):
            read_string(stream)  # Attribute type.
            size, = struct.unpack("<I", stream.read(4))
            attributes[name] = stream.read(size)
        _, _, channel = attributes[b"channels"].partition(b"\x00")
        expected_channel = struct.pack("<i4xii", 2, 1, 1) + b"\x00"
        if attributes[b"compression"] != b"\x00" or channel != expected_channel:
            raise ValueError(f"Expected one uncompressed float channel in Object Index EXR: {path}")
        left, top, right, bottom = struct.unpack("<4i", attributes[b"dataWindow"])
        width, height = right - left + 1, bottom - top + 1
        offsets = struct.unpack(f"<{height}Q", stream.read(8 * height))
        values = np.empty((height, width), dtype=np.float32)
        for offset in offsets:
            stream.seek(offset)
            y, size = struct.unpack("<ii", stream.read(8))
            if not top <= y <= bottom or size != width * 4:
                raise ValueError(f"Unexpected scanline in Object Index EXR: {path}")
            values[y - top] = np.frombuffer(stream.read(size), dtype="<f4")
    return values


def read_ids(path, objects):
    values = read_index_exr(path)
    if (not np.isfinite(values).all() or np.any(values != np.rint(values))
            or np.any((values < 0) | (values > 65535))):
        raise ValueError("Object Index EXR contains values outside the integer ID range")
    ids = values.astype(np.uint16)
    counts = np.bincount(ids.ravel())
    unknown = set(np.flatnonzero(counts)) - objects.keys() - {0}
    if unknown:
        raise ValueError(f"Object Index EXR contains IDs missing from manifest: {sorted(unknown)}")
    return ids, counts


def pixel_stats(ids, counts, objects):
    by_class = dict.fromkeys(common.OCCLUSION, 0)
    top = []
    for index in np.flatnonzero(counts[1:]) + 1:
        name, record = objects[index]
        count = int(counts[index])
        by_class[record["occlusion"]] += count
        top.append((name, count))
    top.sort(key=lambda item: (-item[1], item[0]))
    return {
        "sky_frac": int(counts[0]) / ids.size,
        "by_class": {key: count / ids.size for key, count in by_class.items()},
        "top_objects": [[name, count / ids.size] for name, count in top[:15]],
    }


def enable_cycles_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
            devices = prefs.get_devices_for_type(backend)
        except (TypeError, RuntimeError):
            continue
        if any(device.type == backend for device in devices):
            for device in devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            return backend
    scene.cycles.device = "CPU"
    return "CPU"


def make_index_output(scene, view_layer):
    scene.render.engine = "CYCLES"
    view_layer.use_pass_object_index = True
    view_layer.pass_alpha_threshold = 0.5
    view_layer.update_render_passes()
    scene.cycles.samples = 1
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    view_layer.cycles.use_denoising = False
    scene.cycles.filter_width = 0.01
    scene.cycles.max_bounces = 1
    scene.cycles.transparent_max_bounces = 32
    graph = bpy.data.node_groups.new("Proof Object Index", "CompositorNodeTree")
    scene.compositing_node_group = graph
    scene.render.use_compositing = True
    render = graph.nodes.new("CompositorNodeRLayers")
    render.layer = view_layer.name
    output = graph.nodes.new("CompositorNodeOutputFile")
    output.format.file_format = "OPEN_EXR_MULTILAYER"
    output.format.color_depth = "32"
    output.format.exr_codec = "NONE"
    output.file_output_items.clear()
    output.file_output_items.new("FLOAT", "id")

    graph.links.new(render.outputs["Object Index"], output.inputs["id"])
    return output


def render_ids(scene, view_layer, cameras, out, objects):
    backend = enable_cycles_gpu(scene)
    output = make_index_output(scene, view_layer)
    palette = id_palette()
    timings, stats = {}, {}
    output.directory = str(out)
    output.file_name = f".proof_index_{uuid.uuid4().hex}"
    exr = out / f"{output.file_name}.exr"
    try:
        for spot, camera in cameras.items():
            scene.camera = camera
            start = time.perf_counter()
            try:
                bpy.ops.render.render()
            except RuntimeError:
                if backend == "CPU":
                    raise
                print(f"Cycles {backend} render failed; retrying on CPU", flush=True)
                scene.cycles.device = backend = "CPU"
                bpy.ops.render.render()
            timings[spot] = time.perf_counter() - start
            ids, counts = read_ids(exr, objects)
            exr.unlink()
            write_png(out / f"{spot}_id.png", ids.astype(">u2"), 16, 0)
            write_png(out / f"{spot}_id_vis.png", palette[ids], 8, 2)
            stats[spot] = pixel_stats(ids, counts, objects)
    finally:
        exr.unlink(missing_ok=True)
    return timings, stats, backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--spots", default="all")
    parser.add_argument("--res-scale", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--preset", default="noon")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--no-id", action="store_true")
    args = parser.parse_args(common.script_args())
    if not (0 < args.res_scale < float("inf")) or args.samples < 1:
        parser.error("--res-scale and --samples must be positive")

    manifest_path = args.manifest or Path(bpy.data.filepath).with_name("world_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spots = manifest["cameras"]
    if args.spots != "all":
        selected = {spot.strip() for spot in args.spots.split(",")}
        missing = selected - spots.keys()
        if missing:
            parser.error(f"unknown camera spots: {', '.join(sorted(missing))}")
        spots = {name: record for name, record in spots.items() if name in selected}
    if not spots:
        parser.error("manifest has no selected cameras")

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    cameras = {name: scene.objects[record["blender_object"]] for name, record in spots.items()}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rgb_times, resolved = {}, {}
    id_times, stats, backend = {}, {}, None
    with VramMonitor() as vram:
        common.setup_render(scene, 1.0, args.samples)
        scene.render.resolution_x = max(1, round(scene.render.resolution_x * args.res_scale))
        scene.render.resolution_y = max(1, round(scene.render.resolution_y * args.res_scale))
        apply_environment(scene, args, manifest)
        view_layer.use_pass_object_index = False
        for spot, camera in cameras.items():
            scene.camera = camera
            if getattr(args, "per_spot_env", False):
                resolved[spot] = args.environment.apply_environment(
                    scene, args.preset, camera=camera, **args.overrides)["sun_resolved"]
            scene.render.filepath = str(out / f"{spot}_rgb.jpg")
            start = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            rgb_times[spot] = time.perf_counter() - start
        if not args.no_id:
            objects = {record["id"]: (name, record) for name, record in manifest["objects"].items()}
            id_times, stats, backend = render_ids(scene, view_layer, cameras, out, objects)

    timing = {
        "method": f"Cycles Object Index (1 sample, {backend})" if backend else None,
        "res_scale": args.res_scale,
        "samples": args.samples,
        "per_spot_rgb_s": rgb_times,
        "per_spot_id_s": id_times,
        "mean_rgb_s": sum(rgb_times.values()) / len(rgb_times),
        "vram_baseline_mib": vram.baseline,
        "vram_peak_mib": vram.peak,
        "gpu_name": vram.gpu_name,
        "blender_version": bpy.app.version_string,
    }
    if "triangles_total" in manifest:
        timing["triangles"] = manifest["triangles_total"]
    if resolved:
        (out / "conditions.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"PART render_proof: spots={len(spots)} rgb_s={[round(value, 2) for value in rgb_times.values()]} "
          f"id_s={[round(value, 2) for value in id_times.values()]} method={timing['method']}",
          flush=True)


if __name__ == "__main__":
    main()
