"""Export weights to ONNX or TensorRT FP16. python scripts/export.py --weights weights/best.pt --format engine"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--format", default="onnx", choices=["onnx", "engine"])
p.add_argument("--imgsz", type=int, default=640)
a = p.parse_args()
print(YOLO(a.weights).export(format=a.format, imgsz=a.imgsz, half=True, dynamic=False, simplify=True))
