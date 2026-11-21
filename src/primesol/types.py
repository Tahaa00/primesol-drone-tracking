"""Shared contracts. Change only with a docs/DECISIONS.md entry."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Detection:
    xyxy: np.ndarray  # (4,) x1,y1,x2,y2 in pixels
    conf: float
    cls: int = 0


@dataclass
class Track:
    track_id: int
    frame: int
    xyxy: np.ndarray
    conf: float
    embedding: np.ndarray | None = field(default=None, repr=False)

    def to_mot(self, img_w: int | None = None, img_h: int | None = None) -> str | None:
        """MOT line: exactly frame,id,left,top,width,height (1-based frame), nothing else.

        Clip to nonnegative coordinates and any supplied image bounds; omit empty boxes.
        """
        x1, y1, x2, y2 = self.xyxy
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if img_w is not None:
            x2 = min(x2, img_w)
        if img_h is not None:
            y2 = min(y2, img_h)
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            return None
        return f"{self.frame},{self.track_id},{x1:.2f},{y1:.2f},{width:.2f},{height:.2f}"
