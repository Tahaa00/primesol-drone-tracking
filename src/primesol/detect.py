"""YOLOv8 detector wrapper."""
from ultralytics import YOLO
from .types import Detection


class Detector:
    def __init__(self, weights: str = "yolov8s.pt", conf: float = 0.25, imgsz: int = 640, device=None):
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, frame) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        b = r.boxes
        return [Detection(xyxy=b.xyxy[i].cpu().numpy(), conf=float(b.conf[i]), cls=int(b.cls[i])) for i in range(len(b))]
