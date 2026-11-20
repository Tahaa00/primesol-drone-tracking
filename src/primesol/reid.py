"""Re-ID gallery: keep stable IDs when a drone leaves and re-enters the frame.

PLACEHOLDER. Current behaviour: identity mapping + gallery bookkeeping.
TODO (task/reid): real embeddings (e.g. colour histogram / small CNN on crops),
match new tracker IDs to lost gallery entries by cosine sim + motion gating.
"""
import numpy as np
from .types import Track


class ReIDGallery:
    def __init__(self, max_age: int = 300, sim_thresh: float = 0.7):
        self.max_age, self.sim_thresh = max_age, sim_thresh
        self.gallery: dict[int, dict] = {}   # stable_id -> {"emb", "last_frame"}
        self.id_map: dict[int, int] = {}     # tracker_id -> stable_id

    def embed(self, frame, xyxy) -> np.ndarray:
        x1, y1, x2, y2 = map(int, xyxy)
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            return np.zeros(48, dtype=np.float32)
        h = np.concatenate([np.histogram(crop[..., c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(np.float32)
        return h / (np.linalg.norm(h) + 1e-6)

    def remap(self, frame, tracks: list[Track]) -> list[Track]:
        for t in tracks:
            t.embedding = self.embed(frame, t.xyxy)
            sid = self.id_map.setdefault(t.track_id, t.track_id)  # TODO: match against lost gallery entries
            self.gallery[sid] = {"emb": t.embedding, "last_frame": t.frame}
            t.track_id = sid
        cutoff = max((t.frame for t in tracks), default=0) - self.max_age
        self.gallery = {k: v for k, v in self.gallery.items() if v["last_frame"] >= cutoff}
        return tracks
