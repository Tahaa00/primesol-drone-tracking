"""Export YOLO weights (option A YOLOv8s or option B YOLO11s) to static ONNX for Hailo-8.

python scripts/export.py --weights weights/best.pt --imgsz 576,1024

Compile the ONNX to a Hailo-8 .hef with the Hailo Dataflow Compiler on
x86 Linux (Colab), not on the Raspberry Pi or Mac. Deploy the .hef on
Raspberry Pi 5 + AI HAT+.
"""
import argparse
from ultralytics import YOLO

def image_size(value: str) -> tuple[int, int]:
    """Parse a positive height,width pair."""
    try:
        height, width = (int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected height,width (for example 576,1024)") from exc
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError("height and width must be positive")
    return height, width


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--weights", required=True)
p.add_argument("--format", default="onnx", choices=["onnx"])
p.add_argument("--imgsz", type=image_size, default="576,1024", help="static height,width (default: 576,1024)")
a = p.parse_args()
print(YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, opset=11, dynamic=False, half=False, simplify=False))
