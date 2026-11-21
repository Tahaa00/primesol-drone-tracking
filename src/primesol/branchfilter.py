"""CPU drone verifier. Runtime dependencies: NumPy, OpenCV, optional ONNX Runtime.

ONNX contract: float32 NCHW, values 0..255; channels are t-2, t-1, t.
The network returns one logit per patch. Scores include sigmoid, not YOLO confidence.
"""
import cv2
import numpy as np


_HANN = {}


def window_side(box):
    """Quantize twice the box max side for integer 64/96-pixel resizes."""
    x1, y1, x2, y2 = box
    s = 2 * max(x2 - x1, y2 - y1)
    return 32 if s < 48 else min(512, 64 * round(float(s) / 64))


def _crop(gray, center, side):
    """Integer square crop, BORDER_REFLECT_101 even for wholly off-image boxes."""
    side = int(side)
    x0 = int(np.floor(float(center[0]) - side / 2))
    y0 = int(np.floor(float(center[1]) - side / 2))
    if 0 <= x0 and 0 <= y0 and x0 + side <= gray.shape[1] and y0 + side <= gray.shape[0]:
        return gray[y0:y0 + side, x0:x0 + side]

    def indices(start, length):
        values = np.arange(start, start + side)
        if length == 1:
            return np.zeros(side, dtype=int)
        period = 2 * (length - 1)
        values %= period
        return np.minimum(values, period - values)
    return gray[np.ix_(indices(y0, gray.shape[0]), indices(x0, gray.shape[1]))]


def _aligned_crop(older, reference, center, side, fallback):
    # Correlate at 96x96, then sample the full-resolution image at the scaled shift.
    search = int(np.ceil(1.5 * side))
    search += (search - side) % 2
    max_shift = (search - side) // 2
    candidate = cv2.resize(_crop(older, center, search), (96, 96),
                           interpolation=cv2.INTER_LINEAR if search < 96 else cv2.INTER_AREA).astype(np.float32)
    candidate -= cv2.mean(candidate)[0]
    size = reference.shape[0]
    if size not in _HANN:
        if len(_HANN) >= 16:
            _HANN.pop(next(iter(_HANN)))
        _HANN[size] = cv2.createHanningWindow((size, size), cv2.CV_32F)
    # OpenCV applies the Hanning window in place; preserve the shared reference.
    shift, response = cv2.phaseCorrelate(reference.copy(), candidate, _HANN[size])
    shift = np.asarray(shift) * (side / 64)
    if (not np.isfinite(shift).all() or not np.isfinite(response)
            or response < 0.1 or max(abs(shift[0]), abs(shift[1])) > max_shift):
        shift = fallback
    return _crop(older, np.asarray(center) + np.rint(shift), side)


def make_patches(frames, boxes, prev_shift=None, align="local"):
    """Return uint8 (N,64,64,3) aligned temporal patches for xyxy pixel boxes.

    frames is oldest first, one or three grayscale uint8 images. A single image
    (or the same object repeated) bypasses alignment. prev_shift is optional
    previous-to-current camera translation (dx,dy), or two such translations
    ordered oldest-to-current, previous-to-current. A single shift is multiplied
    by the older frame's age before being negated for sampling coordinates.
    Weak local correlation falls back to that camera motion, otherwise zero.
    align="global" skips correlation and always uses that motion (or zero).
    With s=2*max(box width,height), window side is 32 if s<48, otherwise
    min(512,64*round(s/64)). Resize uses integer INTER_AREA shrink factors,
    or INTER_LINEAR for 32->64 and the corresponding 48->96 search crop.
    """
    if align not in ("local", "global"):
        raise ValueError('align must be "local" or "global"')
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    output = np.empty((len(boxes), 64, 64, 3), dtype=np.uint8)
    if not len(boxes):
        return output
    if len(frames) == 1:
        frames = [frames[0]] * 3
    if len(frames) != 3:
        raise ValueError("frames must contain one or three grayscale images")
    if any(f.ndim != 2 or f.dtype != np.uint8 or f.shape != frames[-1].shape for f in frames):
        raise ValueError("frames must be equal-sized grayscale uint8 images")
    if not np.isfinite(boxes).all():
        raise ValueError("boxes must be finite")
    shifts = np.zeros((2, 2), np.float32)
    if prev_shift is not None:
        motion = np.asarray(prev_shift, dtype=np.float32)
        if motion.shape == (2,):
            shifts = -np.array([2 * motion, motion])
        elif motion.shape == (2, 2):
            shifts = -motion
        else:
            raise ValueError("prev_shift must be (dx,dy) or two (dx,dy) translations")
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        side = window_side((x1, y1, x2, y2))
        interpolation = cv2.INTER_LINEAR if side < 64 else cv2.INTER_AREA
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        current = _crop(frames[2], center, side)
        current = cv2.resize(current, (64, 64), interpolation=interpolation)
        output[i, :, :, 2] = current
        reference = None
        for channel in (0, 1):
            if frames[channel] is frames[2]:
                output[i, :, :, channel] = current
            else:
                if align == "global":
                    crop = _crop(frames[channel], np.asarray(center) + np.rint(shifts[channel]), side)
                else:
                    if reference is None:
                        # Embed the mean-subtracted current window once;
                        # zero padding contributes no texture.
                        reference = np.zeros((96, 96), np.float32)
                        np.subtract(current, cv2.mean(current)[0],
                                    out=reference[16:80, 16:80], dtype=np.float32)
                    crop = _aligned_crop(frames[channel], reference, center, side, shifts[channel])
                output[i, :, :, channel] = cv2.resize(crop, (64, 64), interpolation=interpolation)
    return output


class FrameBuffer:
    """Own the last three frames; pad video startup with the oldest frame."""
    def __init__(self):
        self.frames = []

    def push(self, gray):
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("FrameBuffer expects grayscale uint8")
        if self.frames and self.frames[-1].shape != gray.shape:
            self.frames.clear()
        self.frames.append(gray.copy())
        self.frames = self.frames[-3:]

    def stack(self):
        if not self.frames:
            raise ValueError("Push a frame before calling stack")
        return [self.frames[0]] * (3 - len(self.frames)) + list(self.frames)


class BranchFilter:
    """ONNX CPU runner; last_ms includes crop/alignment, inference and sigmoid.

    Static ONNX Runtime batches are padded when N fits. Larger batches use one
    OpenCV DNN forward with N inputs (OpenCV can reshape these static exports).
    This preserves one forward per score call for arbitrary box counts.
    """
    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.session = None
        try:
            import onnxruntime as ort
        except ImportError:
            pass
        else:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                               providers=["CPUExecutionProvider"])
        self.last_ms = 0.0
        self.calls = 0
        self.total_ms = 0.0
        self.backend = "none"
        self.last_capped = False

    def score(self, frames, boxes, conf=None, max_boxes=None, align="local", prev_shift=None):
        """Score boxes in input order; capped boxes remain NaN.

        max_boxes selects highest conf first (stable input order for ties), or
        first boxes if conf is absent. last_capped means boxes were omitted.
        prev_shift retains the make_patches camera-motion fallback convention.
        """
        start = cv2.getTickCount()
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if max_boxes is not None and (isinstance(max_boxes, bool)
                                     or not isinstance(max_boxes, (int, np.integer)) or max_boxes < 0):
            raise ValueError("max_boxes must be a nonnegative integer or None")
        if conf is not None:
            conf = np.asarray(conf, dtype=np.float32)
            if conf.shape != (len(boxes),) or not np.isfinite(conf).all():
                raise ValueError("conf must contain one finite confidence per box")
        selected = np.arange(len(boxes))
        self.last_capped = bool(max_boxes is not None and len(boxes) > max_boxes)
        if self.last_capped:
            if conf is not None:
                selected = np.argsort(-conf, kind="stable")
            selected = selected[:max_boxes]
        patches = make_patches(frames, boxes[selected], prev_shift, align=align)
        count = len(patches)
        scores = np.full(len(boxes), np.nan, np.float32)
        if count:
            blob = np.ascontiguousarray(patches.transpose(0, 3, 1, 2), dtype=np.float32)
            batch = self.session.get_inputs()[0].shape[0] if self.session else 0
            if self.session and (not isinstance(batch, int) or count <= batch):
                actual = blob
                if isinstance(batch, int) and count < batch:
                    actual = np.zeros((batch, 3, 64, 64), np.float32)
                    actual[:count] = blob
                logits = self.session.run(None, {self.session.get_inputs()[0].name: actual})[0]
                self.backend = "onnxruntime CPU"
            else:
                self.net.setInput(blob)
                logits = self.net.forward()
                self.backend = "opencv CPU"
            logits = np.asarray(logits).reshape(-1)[:count]
            if len(logits) != count:
                raise ValueError("Model must return one logit per patch")
            scores[selected] = (1 / (1 + np.exp(-np.clip(logits, -80, 80)))).astype(np.float32)
        self.last_ms = (cv2.getTickCount() - start) * 1000 / cv2.getTickFrequency()
        self.calls += 1
        self.total_ms += self.last_ms
        return scores
