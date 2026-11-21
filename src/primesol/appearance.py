"""Optional DINOv2 inference. Runtime needs only NumPy and OpenCV (no torch).

The static ONNX contract is RGB/ImageNet-normalized float32 NCHW, 1x3x224x224,
returning the 384-dimensional CLS token. Model files are external artifacts.
"""
import time

import cv2
import numpy as np


def appearance_blob(frame, box):
    """Square around the measured box with 10% context; no GT or future frames."""
    x1, y1, x2, y2 = np.asarray(box, dtype=float)
    side = max(x2 - x1, y2 - y1) * 1.1
    if not np.isfinite(side) or side <= 0:
        raise ValueError("Invalid appearance crop")
    v = (np.arange(224, dtype=np.float32) + .5) * side / 224 - side / 2
    xx, yy = np.meshgrid(v + (x1 + x2) / 2 - .5, v + (y1 + y2) / 2 - .5)
    crop = cv2.remap(frame, xx.astype(np.float32), yy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    rgb = crop[..., ::-1].astype(np.float32) / 255
    rgb = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def unit_feature(feature):
    feature = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(feature)
    if not len(feature) or not np.isfinite(feature).all() or norm <= 1e-12:
        raise ValueError("Appearance embedding must be finite and nonzero")
    return feature / norm


class DINOAppearance:
    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.calls = 0
        self.durations_ms = []

    def __call__(self, frame, box):
        start = time.perf_counter()
        self.net.setInput(appearance_blob(frame, box))
        result = unit_feature(self.net.forward())
        self.calls += 1
        self.durations_ms.append((time.perf_counter() - start) * 1000)
        return result
