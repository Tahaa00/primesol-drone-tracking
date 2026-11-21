"""Bounding boxes and dataset rows from top-down integer object masks."""

from dataclasses import dataclass

import numpy as np


MIN_VISIBILITY = 0.30


def silhouette_camera(lens, image_width, image_height, window):
    """Keep the original pixel projection in a translated render window."""
    left, top, width, height = window
    # Focal length in pixels is lens_mm * image_width / sensor_width.
    return (
        lens * image_width / width,
        (left + width / 2 - image_width / 2) / width,
        (image_height / 2 - top - height / 2) / width,
    )


@dataclass(frozen=True)
class Box:
    track_id: int
    left: int
    top: int
    width: int
    height: int

    def mot(self, frame):
        return f"{frame},{self.track_id},{self.left},{self.top},{self.width},{self.height},1,1,1"

    def yolo(self, width, height):
        cx = (self.left + self.width / 2) / width
        cy = (self.top + self.height / 2) / height
        return f"0 {cx:.6f} {cy:.6f} {self.width / width:.6f} {self.height / height:.6f}"


def visible_box(mask, track_id, full_pixels, threshold=MIN_VISIBILITY, *, output_id=None):
    """Return (box or None, fraction) using the unobstructed, unclipped pixel count.

    The renderer assigns positive IDs once per clip. An absent ID produces no box
    for this frame and can reappear with the same ID later.
    """
    if track_id < 1:
        raise ValueError("Track IDs must be positive")
    ys, xs = np.nonzero(np.asarray(mask) == track_id)
    if not xs.size or full_pixels <= 0:
        return None, 0.0
    fraction = min(1.0, xs.size / full_pixels)
    if fraction < threshold:
        return None, fraction
    left, top = int(xs.min()), int(ys.min())
    return Box(output_id or track_id, left, top, int(xs.max()) - left + 1, int(ys.max()) - top + 1), fraction


@dataclass(frozen=True)
class Visibility:
    frame: int
    track_id: int
    visible_frac: float
    in_frame_frac: float
    occluder: str | None = None


def visibility_summary(rows):
    """Summarize each track and run-length encode measured full occlusions."""
    tracks, intervals = {}, []
    for row in rows:
        tracks.setdefault(row.track_id, []).append(row)
    stats = {}
    for track_id, observations in sorted(tracks.items()):
        active = None
        observations.sort(key=lambda row: row.frame)
        fractions = [row.visible_frac for row in observations]
        stats[str(track_id)] = {
            "min": min(fractions), "mean": sum(fractions) / len(fractions),
            "frames_under_0.3": sum(fraction < MIN_VISIBILITY for fraction in fractions),
        }
        for row in observations:
            if row.visible_frac == 0 and row.in_frame_frac > 0 and row.occluder:
                if (active and active["end_frame"] == row.frame - 1
                        and active["occluder"] == row.occluder):
                    active["end_frame"] = row.frame
                else:
                    active = {"id": track_id, "start_frame": row.frame,
                              "end_frame": row.frame, "occluder": row.occluder}
                    intervals.append(active)
            else:
                active = None
    return stats, sorted(intervals, key=lambda item: (item["start_frame"], item["id"]))
