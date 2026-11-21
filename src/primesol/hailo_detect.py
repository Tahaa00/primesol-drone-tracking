"""Optional HailoRT NMS detector; importing this module needs no Hailo runtime.

Uses the HailoRT 4.23 public InferModel and InferVStreams APIs. HEF must expose one
NHWC RGB image input and one HAILO_NMS_BY_CLASS output. No raw-head decoding,
Torch, model download or Hailo runtime installation occurs here.
"""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import queue
import sys
import time

import cv2
import numpy as np


# Failed fences must not let Python release DMA buffers or their native owners.
# New opens first retry these owners, so repeated failures cannot add contexts.
_UNFENCED_DETECTORS = set()


def geometry(source, target):
    """Actual integer letterbox dimensions and offsets, in width/height order."""
    sw, sh = source
    tw, th = target
    if min(sw, sh, tw, th) <= 0:
        raise ValueError('Source and HEF dimensions must be positive')
    ratio = min(tw / sw, th / sh)
    rw, rh = max(1, round(sw * ratio)), max(1, round(sh * ratio))
    return rw, rh, (tw-rw)//2, (th-rh)//2


def prepare_rgb(frame, target):
    """BGR uint8 HWC -> letterboxed contiguous RGB uint8 NHWC batch of one."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Detector input must be BGR uint8 HWC with three channels')
    height, width = frame.shape[:2]
    tw, th = target
    rw, rh, left, top = geometry((width, height), target)
    data = np.full((th, tw, 3), 114, np.uint8)
    resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    data[top:top+rh, left:left+rw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(data[None])


def decode_nms(output, source, target, threshold, class_count, selected_classes=None):
    """Native [batch][class][N, y1,x1,y2,x2,score] -> Nx6 xyxy,score,class.

    Preserve score and class index while undoing rounded letterboxing. Invalid,
    empty, padding-only and low-confidence rows are omitted. All HEF classes are
    eligible unless a caller explicitly selects class indices.
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Detection threshold must be finite and within [0,1]')
    if len(output) != 1 or len(output[0]) != class_count:
        raise ValueError('NMS batch/class dimensions do not match HEF metadata')
    selected = set(range(class_count)) if selected_classes is None else set(selected_classes)
    if any(not isinstance(c, (int, np.integer)) or c < 0 or c >= class_count for c in selected):
        raise ValueError('Selected class index is outside HEF class metadata')
    sw, sh = source
    tw, th = target
    rw, rh, left, top = geometry(source, target)
    chunks = []
    for class_id, values in enumerate(output[0]):
        if class_id not in selected:
            continue
        rows = np.asarray(values, dtype=np.float32)
        if not rows.size:
            continue
        if rows.ndim != 2 or rows.shape[1] != 5:
            raise ValueError('NMS class output must have shape (detections,5)')
        rows = rows[np.isfinite(rows).all(1) & (rows[:,4] >= threshold) & (rows[:,4] <= 1)]
        boxes = rows[:, [1,0,3,2]].copy()
        boxes *= [tw, th, tw, th]
        boxes -= [left, top, left, top]
        boxes *= [sw/rw, sh/rh, sw/rw, sh/rh]
        boxes = np.clip(boxes, [0,0,0,0], [sw,sh,sw,sh])
        valid = np.all(boxes[:,2:] > boxes[:,:2], axis=1)
        chunks.append(np.column_stack((boxes[valid], rows[valid,4], np.full(valid.sum(), class_id))))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.empty((0,6), np.float32)


class ScoreCalibration:
    """Explicit, HEF-hash-bound monotone logistic remap; never loaded implicitly."""

    def __init__(self, path, hef):
        self.config = json.loads(Path(path).read_text())
        c = self.config
        with Path(hef).open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if c.get('hef_sha256') != digest:
            raise ValueError('Score calibration HEF SHA256 mismatch')
        if c.get('method') != 'logistic_logit' or c.get('version') != 1:
            raise ValueError('Unsupported score calibration format')
        self.a, self.b = float(c['a']), float(c['b'])
        if not np.isfinite([self.a, self.b]).all() or self.a <= 0:
            raise ValueError('Score calibration must be finite and monotonic')

    def __call__(self, scores):
        x = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1-1e-7)
        z = np.clip(self.a * (np.log(x)-np.log1p(-x)) + self.b, -700, 700)
        return 1 / (1 + np.exp(-z))


class HailoDetector:
    """Context-managed synchronous or ordered asynchronous detector.

    ``detect`` returns image-space xyxy, score and zero-based HEF class index.
    Callers should use a drone-trained HEF; class names are not embedded in the
    native output. The downstream sky tracker currently consumes boxes/scores.
    """
    backend = 'hailo'

    def __init__(self, hef, *, classes=None, runtime=None, inflight=0, score_calibration=None):
        if not isinstance(inflight,int) or not 0 <= inflight <= 16:
            raise ValueError('Hailo inflight must be an integer within [0,16]')
        self.inflight = inflight
        self.path = str(hef)
        self.score_calibration = ScoreCalibration(score_calibration, hef) if score_calibration else None
        self.selected_classes = None if classes is None else tuple(classes)
        self._runtime = runtime
        self._stack = None
        self._pipeline = None
        self._slots = []
        self._configured = None
        self._shutdown_requested = False

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError('Hailo detector is already open')
        if not Path(self.path).is_file():
            raise ValueError('HEF file does not exist')
        for retained in tuple(_UNFENCED_DETECTORS):
            try:
                retained.close()
            except Exception as exc:
                raise RuntimeError('Hailo cleanup is pending; jobs and buffers are retained') from exc
        self._shutdown_requested = False
        hp = self._runtime
        if hp is None:
            try:
                import hailo_platform as hp
            except ImportError as exc:
                raise RuntimeError('Hailo mode requires the Pi-installed compatible hailo_platform runtime') from exc
        self._stack = ExitStack()
        try:
            hef = hp.HEF(self.path)
            inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError('Require one NHWC image input and one NMS output')
            inp, out = inputs[0], outputs[0]
            if len(inp.shape) != 3 or inp.shape[2] != 3 or 'NHWC' not in str(inp.format.order):
                raise ValueError('HEF input must be three-channel NHWC RGB')
            if 'HAILO_NMS_BY_CLASS' not in str(out.format.order):
                raise ValueError('HEF must include HAILO_NMS_BY_CLASS; raw YOLO heads are unsupported')
            self.target = (int(inp.shape[1]), int(inp.shape[0]))
            self.class_count = int(out.nms_shape.number_of_classes)
            if min(*self.target, self.class_count) <= 0:
                raise ValueError('HEF has invalid input dimensions or class count')
            if self.selected_classes is not None and any(
                not isinstance(c, (int,np.integer)) or c < 0 or c >= self.class_count for c in self.selected_classes
            ):
                raise ValueError('Selected class index is outside HEF class metadata')
            self.input_name, self.output_name = inp.name, out.name
            if self.inflight:
                params = hp.VDevice.create_params()
                params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
                device = self._stack.enter_context(hp.VDevice(params))
                model = device.create_infer_model(self.path)
                model.set_batch_size(1)
                model.input().set_format_type(hp.FormatType.UINT8)
                model.output(out.name).set_format_type(hp.FormatType.FLOAT32)
                self._configured = self._stack.enter_context(model.configure())
                self._slots = []
                for _ in range(self.inflight):
                    data = np.empty(inp.shape,np.uint8)
                    outputs = {out.name: np.empty(model.output(out.name).shape,np.float32)}
                    binding = self._configured.create_bindings(output_buffers=outputs)
                    binding.input().set_buffer(data)
                    self._slots.append({'data':data,'binding':binding,'job':None})
                return self
            device = self._stack.enter_context(hp.VDevice())
            params = hp.ConfigureParams.create_from_hef(hef, interface=hp.HailoStreamInterface.PCIe)
            groups = device.configure(hef, params)
            if len(groups) != 1:
                raise ValueError('HEF must contain exactly one network group')
            group = groups[0]
            ip = hp.InputVStreamParams.make(group, format_type=hp.FormatType.UINT8, timeout_ms=10000)
            op = hp.OutputVStreamParams.make(group, format_type=hp.FormatType.FLOAT32, timeout_ms=10000)
            self._pipeline = self._stack.enter_context(hp.InferVStreams(group, ip, op, tf_nms_format=False))
            self._stack.enter_context(group.activate(group.create_params()))
            return self
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup:
                exc.add_note(str(cleanup))
            raise

    def _decode(self, output, source, target, threshold, class_count, selected_classes=None):
        if self.score_calibration is None:
            return decode_nms(output, source, target, threshold, class_count, selected_classes)
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Detection threshold must be finite and within [0,1]')
        rows = decode_nms(output, source, target, 0, class_count, selected_classes)
        rows[:, 4] = self.score_calibration(rows[:, 4])
        return rows[rows[:, 4] >= threshold]

    def detect(self, frame, threshold=.05):
        if self._pipeline is None:
            raise RuntimeError('Open HailoDetector as a context manager before detecting')
        data = prepare_rgb(frame, self.target)
        outputs = self._pipeline.infer({self.input_name: data})
        if self.output_name not in outputs:
            raise ValueError('Hailo inference did not return the configured NMS output')
        return self._decode(outputs[self.output_name], (frame.shape[1],frame.shape[0]),
                          self.target, threshold, self.class_count, self.selected_classes)

    def stream(self, frames, threshold=.05):
        """Bounded ordered inference; buffers remain owned through consumer use.

        Device callbacks only enqueue completion. Out-of-order completion never
        changes video frame order. Cleanup attempts to fence all outstanding jobs
        on failure or early consumer exit before closing the device. Failed fences
        retain the native owners and buffers; callers may retry ``close()``.
        """
        if not self.inflight:
            for frame in frames:
                start = time.perf_counter()
                frame.detections = self.detect(frame.image,threshold)
                frame.detector_ms = (time.perf_counter()-start)*1000
                yield frame
            return
        if self._stack is None:
            raise RuntimeError('Open HailoDetector before inference')
        if self._shutdown_requested or any(slot['job'] is not None for slot in self._slots):
            raise RuntimeError('Hailo cleanup must finish before another inference stream')
        pending, completed = {}, {}
        notifications = queue.Queue(self.inflight)
        free = list(self._slots)
        frames, eof, sequence = iter(frames), False, 0
        try:
            while not eof or pending:
                while free and not eof:
                    try:
                        frame = next(frames)
                    except StopIteration:
                        eof = True
                        break
                    sequence += 1
                    slot = free.pop()
                    start = time.perf_counter()
                    np.copyto(slot['data'],prepare_rgb(frame.image,self.target)[0])
                    self._configured.wait_for_async_ready(timeout_ms=10000,frames_count=1)
                    pending[sequence] = (slot,frame,start)
                    def callback(completion_info,index=sequence):
                        notifications.put_nowait((index,time.perf_counter(),completion_info.exception))
                    slot['job'] = self._configured.run_async([slot['binding']],callback=callback)
                if not pending:
                    break
                index = next(iter(pending))
                while index not in completed:
                    try:
                        key,finished,error = notifications.get(timeout=10)
                    except queue.Empty as exc:
                        raise TimeoutError('Hailo asynchronous completion timed out') from exc
                    if error is not None:
                        raise RuntimeError(f'Hailo asynchronous inference failed: {error}')
                    completed[key] = finished
                slot,frame,started = pending[index]
                finished = completed.pop(index)
                slot['job'].wait(10000)
                slot['job'] = None
                raw = [slot['binding'].output(self.output_name).get_buffer()]
                before = time.perf_counter()
                frame.detections = self._decode(raw,(frame.image.shape[1],frame.image.shape[0]),
                                             self.target,threshold,self.class_count,self.selected_classes)
                frame.detector_ms = (finished-started + time.perf_counter()-before)*1000
                yield frame
                del pending[index]
                free.append(slot)
        finally:
            primary = sys.exc_info()[1]
            try:
                issues = self._finish_jobs()
                if issues:
                    raise RuntimeError('Hailo cleanup required forced shutdown: '+'; '.join(issues))
            except Exception as cleanup:
                if primary is None:
                    raise
                primary.add_note(str(cleanup))

    def _fence_jobs(self, deadline):
        errors = []
        for slot in self._slots:
            if slot['job'] is None:
                continue
            remaining = deadline-time.perf_counter()
            if remaining <= 0:
                errors.append('job cleanup deadline expired')
                continue
            try:
                # HailoRT 4.23's native Python wait can spend this timeout twice:
                # once on the job and once on its Python callback.
                slot['job'].wait(max(1,int(remaining*500)))
            except Exception as exc:
                errors.append(str(exc))
            else:
                slot['job'] = None  # Only a successful fence proves ownership ended.
        return errors

    def _finish_jobs(self):
        issues = []
        try:
            # Once an abort has been attempted, retries only poll for late fences;
            # they never restart a long wait or repeatedly abort the native model.
            errors = self._fence_jobs(time.perf_counter()+(.05 if self._shutdown_requested else 10))
            if errors and not self._shutdown_requested:
                self._shutdown_requested = True
                issues.append('shutdown requested after failed job wait')
                try:
                    self._configured.shutdown()
                except Exception as exc:
                    issues.append('shutdown failed: '+str(exc))
                errors = self._fence_jobs(time.perf_counter()+1)
            if any(slot['job'] is not None for slot in self._slots):
                _UNFENCED_DETECTORS.add(self)
                detail = errors+issues
                raise RuntimeError('Hailo cleanup failed; jobs, buffers and contexts retained: '+'; '.join(detail))
            _UNFENCED_DETECTORS.discard(self)
            return issues
        except BaseException:
            if any(slot['job'] is not None for slot in self._slots):
                _UNFENCED_DETECTORS.add(self)
            raise

    def metadata(self):
        return {'backend': self.backend, 'input_width': self.target[0],
                'input_height': self.target[1], 'hef_classes': self.class_count,
                'selected_classes': self.selected_classes,
                'inference': 'asynchronous' if self.inflight else 'synchronous', 'inflight': self.inflight,
                'score_calibration': self.score_calibration.config if self.score_calibration else None,
                'input_color': 'RGB', 'input_type': 'uint8', 'nms': 'HEF by-class'}

    def close(self):
        if self._stack is not None:
            issues = self._finish_jobs()
            # Do not close either native owner until every submitted job and
            # callback is fenced. A timeout retains this detector for a retry.
            stack, self._stack = self._stack, None
            self._pipeline = None
            stack.close()
            if issues:
                raise RuntimeError('Hailo cleanup required forced shutdown: '+'; '.join(issues))

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if exc_value is None:
                raise
            exc_value.add_note(str(cleanup))
