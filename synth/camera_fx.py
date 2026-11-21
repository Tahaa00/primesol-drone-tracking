"""Phone camera effects for linear RGB renders and uint8 BGR video frames."""

import re
import subprocess
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import cv2
import numpy as np


def sample_camera_params(rng, preset="daylight_phone") -> dict:
    """Sample a camera setup to reuse across the frames of one clip."""
    if preset != "daylight_phone":
        raise ValueError(f"Unknown camera preset: {preset!r}")

    iso = int(rng.integers(50, 201))
    # Anchor at the low end of the Xiaomi ISO range and model ISO as gain.
    # In normalized linear space the shot coefficient scales with gain, and
    # the variance of input-referred read noise scales with gain squared.
    gain = iso / 800
    return {
        "shutter_s": 1 / float(rng.uniform(500, 2000)),
        "readout_ms": float(rng.uniform(5, 30)),
        "iso": iso,
        "lam_shot": 2.4e-3 * gain,
        "lam_read": 1.8e-5 * gain**2,
        "psf_sigma": float(rng.uniform(0.8, 1.5)),
        "sharpen_radius": int(rng.integers(1, 4)),
        "sharpen_amount": float(rng.uniform(0.3, 1.0)),
        "ev_bias": float(rng.uniform(-2, -1)),
        "crf": int(rng.integers(23, 31)),
    }


def _planes(frame):
    return frame if isinstance(frame, tuple) else (frame,)


def motion_blur_subframes(render_fn, t0, shutter_s, n=12):
    """Average midpoint samples over an exposure starting at t0, in seconds.

    The renderer can return a float32 RGB(A) array or an (RGB, alpha) tuple.
    Use premultiplied RGB for transparent layers that will be composited later.
    """
    if shutter_s == 0:
        return render_fn(t0)
    if shutter_s < 0 or n < 1:
        raise ValueError("shutter_s must be nonnegative and n must be positive")

    step = shutter_s / n
    first = render_fn(t0 + 0.5 * step)
    # Promote integer renders to float so the running sum cannot wrap around.
    sums = tuple(plane.astype(np.result_type(plane.dtype, np.float32))
                 for plane in _planes(first))
    for sample in range(1, n):
        frame = render_fn(t0 + (sample + 0.5) * step)
        for total, plane in zip(sums, _planes(frame), strict=True):
            total += plane
    averages = tuple(total / n for total in sums)
    return averages if isinstance(first, tuple) else averages[0]


def rolling_shutter(frames_at_times_fn, H, readout_ms):
    """Assemble a frame from rows exposed at y/H of the readout interval.

    The callback takes a time in seconds relative to the first row and
    returns a full frame or an (RGB, alpha) tuple. This samples once per row.
    """
    if H < 1 or readout_ms < 0:
        raise ValueError("H must be positive and readout_ms must be nonnegative")

    first = frames_at_times_fn(0.0)
    planes = _planes(first)
    if any(plane.shape[0] != H for plane in planes):
        raise ValueError("H must match the rendered frame height")
    if readout_ms == 0:
        return first

    output = tuple(np.empty_like(plane) for plane in planes)
    for dst, src in zip(output, planes, strict=True):
        dst[0] = src[0]
    row_period_s = readout_ms / (1000 * H)
    for y in range(1, H):
        frame = frames_at_times_fn(y * row_period_s)
        for dst, src in zip(output, _planes(frame), strict=True):
            dst[y] = src[y]
    return output if isinstance(first, tuple) else output[0]


def _add_sensor_noise(image, lam_shot, lam_read, rng):
    """Apply signal-dependent shot noise and independent Gaussian read noise."""
    noisy = image
    if lam_shot > 0:
        noisy = rng.poisson(image / lam_shot).astype(np.float32) * lam_shot
    if lam_read > 0:
        read_noise = rng.normal(0, np.sqrt(lam_read), image.shape).astype(np.float32)
        noisy = noisy + read_noise
    return noisy


def apply_sensor(img_linear, params, rng):
    """Render an exposed linear RGB image to display-ready uint8 BGR."""
    image = np.asarray(img_linear, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("img_linear must have shape (height, width, 3)")

    exposure = 2.0 ** params.get("ev_bias", 0.0)
    signal = np.maximum(image * exposure, 0)
    # The lens PSF acts on the light before the sensor, so noise is added after it.
    sigma = params["psf_sigma"]
    if sigma > 0:
        signal = cv2.GaussianBlur(signal, (0, 0), sigma)
    noisy = _add_sensor_noise(signal, params["lam_shot"], params["lam_read"], rng)

    # The shoulder meets the linear part with unit slope and approaches white.
    knee = 0.75
    headroom = 1 - knee
    highlights = np.maximum(noisy - knee, 0)
    tone = np.clip(noisy, 0, knee) - headroom * np.expm1(-highlights / headroom)
    display = tone ** (1 / 2.2)

    radius = params["sharpen_radius"]
    amount = params["sharpen_amount"]
    if radius > 0 and amount > 0:
        size = 2 * radius + 1
        lowpass = cv2.GaussianBlur(display, (size, size), 0)
        display += amount * (display - lowpass)

    rgb = np.rint(255 * np.clip(display, 0, 1)).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_frame(frame):
    if isinstance(frame, (str, Path)):
        data = np.fromfile(frame, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError(f"Could not decode frame: {frame}")
        frame = image
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3
            or frame.shape[2] != 3 or frame.dtype != np.uint8):
        raise ValueError("Frames must be H x W x 3 uint8 BGR arrays")
    return frame


def _frame_sort_key(path):
    return [int(part) if index % 2 else part
            for index, part in enumerate(re.split(r"(\d+)", path.name.lower()))]


def encode_like_phone(frames_dir_or_list, out_mp4, crf, fps) -> Path:
    """Encode image paths or uint8 BGR arrays with FFmpeg's libx264.

    Directories are read in numeric filename order. Iterables keep their
    supplied order. Odd dimensions are padded to support YUV 4:2:0 output.
    """
    frames = frames_dir_or_list
    if isinstance(frames, (str, Path)):
        image_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        frames = sorted(
            (path for path in Path(frames).iterdir()
             if path.is_file() and path.suffix.lower() in image_suffixes),
            key=_frame_sort_key,
        )
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("At least one frame is required")
    first = _bgr_frame(first)
    height, width = first.shape[:2]
    if min(height, width) < 1 or fps <= 0:
        raise ValueError("Frame dimensions and fps must be positive")

    output = Path(out_mp4)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as temp:
        encoded = Path(temp.name)
    try:
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(encoded),
        ]
        with TemporaryFile(dir=output.parent) as log:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log) as proc:
                try:
                    with proc.stdin as stream:
                        for frame in chain((first,), map(_bgr_frame, frames)):
                            if frame.shape != first.shape:
                                raise ValueError("All frames must have the same dimensions")
                            stream.write(frame.tobytes())
                except BrokenPipeError:
                    pass  # Report the encoder diagnostic below.
                except BaseException:
                    proc.kill()
                    raise
                if proc.wait() != 0:
                    log.seek(0)
                    detail = log.read().decode(errors="replace").strip()
                    raise RuntimeError(f"FFmpeg encoding failed: {detail}")
        encoded.replace(output)
    finally:
        encoded.unlink(missing_ok=True)
    return output
