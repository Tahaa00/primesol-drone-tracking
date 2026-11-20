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

    def to_mot(self) -> str:
        """MOTChallenge line: frame,id,x,y,w,h,conf,-1,-1,-1 (1-based frame)."""
        x1, y1, x2, y2 = self.xyxy
        return f"{self.frame},{self.track_id},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{self.conf:.3f},-1,-1,-1"
