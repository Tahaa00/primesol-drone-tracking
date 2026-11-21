"""Image-space lens and rolling-shutter effects for rendered shot frames."""

from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import sys

import cv2
import numpy as np

from synth3d.labels import Box


@dataclass(frozen=True)
class Region:
    """A visible mask cropped to its occupied pixel bounds."""

    left: int
    top: int
    pixels: np.ndarray

    @classmethod
    def from_box(cls, box):
        return cls(box.left, box.top, np.ones((box.height, box.width), dtype=bool))

    def box(self, track_id):
        y, x = np.nonzero(self.pixels)
        if x.size:
            return Box(track_id, self.left + int(x.min()), self.top + int(y.min()),
                       int(x.max() - x.min() + 1), int(y.max() - y.min() + 1))


def track_velocities(boxes, frame, step_s):
    """Estimate pixels/second using adjacent observations without bridging gaps."""
    if step_s <= 0:
        return {}
    before, after = boxes.get(frame - 1, {}), boxes.get(frame + 1, {})
    velocities = {}
    for track_id, current in boxes[frame].items():
        start, end = before.get(track_id), after.get(track_id)
        intervals = int(start is not None) + int(end is not None)
        if intervals:
            start, end = start or current, end or current
            velocities[track_id] = (
                (end.left - start.left + (end.width - start.width) / 2) / (intervals * step_s),
                (end.top - start.top + (end.height - start.height) / 2) / (intervals * step_s),
            )
    return velocities


def _warp_region(region, shape, velocity, readout_s):
    """Inverse-sample the visible mask and return corresponding RGB pixel indices."""
    height, width = shape
    out_y = np.arange(height)
    row_time = out_y * (readout_s / height)
    vx, vy = velocity
    src_y = out_y - np.rint(vy * row_time).astype(int) - region.top
    valid = (src_y >= 0) & (src_y < region.pixels.shape[0])
    out_y, src_y = out_y[valid], src_y[valid]
    dy, dx = np.nonzero(region.pixels[src_y])
    sx, sy = dx + region.left, src_y[dy] + region.top
    y = out_y[dy]
    x = sx + np.rint(vx * row_time[y]).astype(int)
    inside = (x >= 0) & (x < width)
    return y[inside], x[inside], sy[inside], sx[inside]


def _scene_warp(image, neighbor, interval_s, readout_s, moving_source):
    """Estimate background and unlabeled motion from adjacent rendered RGB."""
    if neighbor is None or not interval_s or np.array_equal(image, neighbor):
        return image.copy() if moving_source is None else cv2.inpaint(
            image, moving_source, 3, cv2.INPAINT_TELEA)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    other = cv2.cvtColor(neighbor, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    flow = cv2.calcOpticalFlowFarneback(gray, other, None, .5, 3, 19, 3, 5, 1.2, 0)
    if moving_source is not None:
        image = cv2.inpaint(image, moving_source, 3, cv2.INPAINT_TELEA)
        # Use nearby background motion where tracked objects supply their own warp.
        support = cv2.dilate(moving_source, np.ones((9, 9), dtype=np.uint8))
        for channel in range(2):
            flow[..., channel] = cv2.inpaint(flow[..., channel].copy(), support, 3, cv2.INPAINT_NS)

    y, x = np.indices((height, width), dtype=np.float32)
    fraction = y * (readout_s / (height * interval_s))
    src_x, src_y = x, y
    for _ in range(2):
        delta = cv2.remap(flow, src_x, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        src_x = x - delta[..., 0] * fraction
        src_y = y - delta[..., 1] * fraction
    return cv2.remap(image, src_x, src_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def rolling_shutter(image, regions, velocities, readout_s, *, neighbor=None, interval_s=0):
    """Sample each output row at t0 + y / H * readout_s.

    Track pixels and their visible masks share exact source coordinates. Dense flow
    estimates motion elsewhere when an adjacent RGB frame is available.
    """
    moving = {track_id for track_id in regions if any(velocities.get(track_id, (0, 0)))}
    if not readout_s or (not moving and (neighbor is None or not interval_s)):
        return image, regions

    moving_source = None
    if moving:
        moving_source = np.zeros(image.shape[:2], dtype=np.uint8)
        for track_id in moving:
            region = regions[track_id]
            h, w = region.pixels.shape
            moving_source[region.top:region.top + h, region.left:region.left + w] |= region.pixels
    result = _scene_warp(image, neighbor, interval_s, readout_s, moving_source)
    warped = {}
    for track_id, region in regions.items():
        y, x, sy, sx = _warp_region(region, image.shape[:2], velocities.get(track_id, (0, 0)), readout_s)
        if x.size:
            result[y, x] = image[sy, sx]
            left, top = int(x.min()), int(y.min())
            pixels = np.zeros((int(y.max()) - top + 1, int(x.max()) - left + 1), dtype=bool)
            pixels[y - top, x - left] = True
            warped[track_id] = Region(left, top, pixels)
    return result, warped


class Lens:
    """Seeded screen-space smudges and soft refractive water drops."""

    def __init__(self, seed, dirt, drops):
        self.dirt, self.drops = dirt, drops
        self.smudges = self._spots(Random(f"{seed}:lens-dirt"), 14, .03, .135, .35)
        self.droplets = self._spots(Random(f"{seed}:lens-drops"), 20, .013, .076, .62)

    @staticmethod
    def _spots(rng, count, small, large, min_aspect):
        return [(rng.random(), rng.random(), rng.uniform(small, large),
                 rng.uniform(min_aspect, 1), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
                for _ in range(count)]

    @staticmethod
    def _patch(shape, spot, time_s, drift):
        h, w = shape
        u, v, radius, aspect, angle, phase = spot
        cx = u * w + drift * h * (np.sin(phase + .7 * time_s) - np.sin(phase))
        cy = v * h + drift * h * (np.cos(phase + .5 * time_s) - np.cos(phase))
        r = max(1, radius * h)
        xs = slice(max(0, int(cx - 2 * r)), min(w, int(cx + 2 * r) + 1))
        ys = slice(max(0, int(cy - 2 * r)), min(h, int(cy + 2 * r) + 1))
        x, y = np.meshgrid(np.arange(xs.start, xs.stop, dtype=np.float32),
                           np.arange(ys.start, ys.stop, dtype=np.float32))
        dx, dy = x - np.float32(cx), y - np.float32(cy)
        a, b = np.float32(np.cos(angle)), np.float32(np.sin(angle))
        d2 = (((a * dx + b * dy) / np.float32(r)) ** 2
              + ((a * dy - b * dx) / np.float32(r * aspect)) ** 2)
        return ys, xs, x, y, dx, dy, d2

    def apply(self, image, time_s):
        opacity = np.zeros(image.shape[:2], dtype=np.float32)
        if not (self.dirt or self.drops):
            return image, opacity
        result = image.astype(np.float32)
        if self.drops:
            blur = cv2.GaussianBlur(image, (0, 0), max(.7, image.shape[0] * .003))
            for spot in self.droplets[:int(np.ceil(len(self.droplets) * self.drops))]:
                ys, xs, x, y, dx, dy, d2 = self._patch(opacity.shape, spot, time_s, .004)
                core = np.exp(-2.2 * d2)
                edge = np.exp(-15 * (np.sqrt(d2) - .70) ** 2)
                weight = self.drops * np.clip((1.1 - d2) * 2.3, 0, 1)
                refracted = cv2.remap(blur, x - .85 * dx * core, y - .85 * dy * core,
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                glint = self.drops * edge * np.where(dx + dy < 0, 36, -22)
                result[ys, xs] += weight[..., None] * (
                    refracted.astype(np.float32) + glint[..., None] - result[ys, xs])
        if self.dirt:
            for i, spot in enumerate(self.smudges[:int(np.ceil(len(self.smudges) * self.dirt))]):
                ys, xs, _, _, _, _, d2 = self._patch(opacity.shape, spot, time_s, .001)
                alpha = self.dirt * np.exp(-2.8 * d2) * (1 if i % 3 == 0 else .57)
                opacity[ys, xs] += (1 - opacity[ys, xs]) * alpha
            result += opacity[..., None] * (np.array([46, 37, 29], dtype=np.float32) - result)
        return np.rint(result.clip(0, 255)).astype(np.uint8), opacity


def lens_occlusion(opacity, box):
    """Return the fraction of the labeled box covered by at least 80% opaque dirt."""
    crop = opacity[box.top:box.top + box.height, box.left:box.left + box.width]
    return float(np.mean(crop >= .8)) if crop.size else 0.0


def process_frames(read_frame, boxes, camera, seed, step_s, *, regions=None):
    """Yield processed RGB, labels, and lens coverage in frame order.

    Pass actual visible regions for native renders. Existing RGB-only clips
    can use the bounding rectangle of each saved label as a mask proxy.
    """
    lens = Lens(seed, camera["lens_dirt"], camera["lens_drops"])
    readout = camera["readout_ms"] / 1000 if camera["rolling_shutter"] else 0
    if regions is None:
        regions = {n: {box.track_id: Region.from_box(box) for box in items} for n, items in boxes.items()}
    positions = {n: {track_id: region.box(track_id) for track_id, region in items.items()}
                 for n, items in regions.items()} if readout else {}
    previous, current = None, None
    frame_numbers = sorted(boxes)
    for i, frame in enumerate(frame_numbers):
        if current is None:
            current = read_frame(frame)
        following = read_frame(frame_numbers[i + 1]) if readout and i + 1 < len(frame_numbers) else None
        processed, warped = rolling_shutter(
            current, regions[frame], track_velocities(positions, frame, step_s) if readout else {},
            readout, neighbor=following if following is not None else previous,
            interval_s=step_s if following is not None else -step_s)
        updated = boxes[frame]
        if readout:
            updated = [warped[box.track_id].box(box.track_id) for box in updated if box.track_id in warped]
        processed, opacity = lens.apply(processed, (frame - 1) * step_s)
        yield frame, processed, updated, {box.track_id: lens_occlusion(opacity, box) for box in updated}
        previous, current = current, following


def read_rgb(path):
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"Cannot decode frame {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def write_rgb(path, rgb):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise ValueError(f"Cannot encode frame {path}")
    data.tofile(path)


def _process_job(path):
    job = json.loads(path.read_text(encoding="utf-8"))
    frames = Path(job["frames"])
    boxes = {int(frame): [Box(**box) for box in items] for frame, items in job["boxes"].items()}
    regions = None
    if job["masks"]:
        regions = {}
        for frame in boxes:
            with np.load(Path(job["masks"]) / f"{frame:06d}.npz") as data:
                regions[frame] = {int(key): Region(*(int(v) for v in data[f"xy_{key}"]), data[key])
                                  for key in data.files if not key.startswith("xy_")}
    paths = {frame: frames / f"{frame:06d}.jpg" for frame in boxes}
    updated, coverage = {}, []
    for frame, rgb, labels, fractions in process_frames(lambda n: read_rgb(paths[n]), boxes, job["camera"],
                                                        job["seed"], job["step_s"], regions=regions):
        write_rgb(paths[frame], rgb)
        updated[frame] = [vars(box) for box in labels]
        coverage.extend({"frame": frame, "id": track_id, "fraction": value}
                        for track_id, value in fractions.items())
    path.write_text(json.dumps({"boxes": updated, "lens_occlusion": coverage}), encoding="utf-8")


if __name__ == "__main__":
    _process_job(Path(sys.argv[1]))
