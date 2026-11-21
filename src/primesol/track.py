"""YOLOv8 detection + tracking via Ultralytics trackers (BoT-SORT / ByteTrack)."""
from ultralytics import YOLO
from .types import Track
from .reid import ReIDGallery


class Tracker:
    def __init__(self, weights: str = "yolov8s.pt", tracker: str = "configs/botsort_drone.yaml",
                 conf: float = 0.25, imgsz: int = 640, device=None, reid: ReIDGallery | None = None):
        self.model = YOLO(weights)
        self.tracker, self.conf, self.imgsz, self.device = tracker, conf, imgsz, device
        self.reid = reid
        self.frame_idx = 0

    def update(self, frame) -> list[Track]:
        self.frame_idx += 1
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf,
                             imgsz=self.imgsz, device=self.device, verbose=False)[0]
        b = r.boxes
        if b.id is None:
            return []
        tracks = [Track(track_id=int(b.id[i]), frame=self.frame_idx, xyxy=b.xyxy[i].cpu().numpy(),
                        conf=float(b.conf[i])) for i in range(len(b))]
        if self.reid is not None:
            tracks = self.reid.remap(frame, tracks)
        return tracks
