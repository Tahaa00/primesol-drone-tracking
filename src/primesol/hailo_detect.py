"""Optional HailoRT NMS detector; importing this module needs no Hailo runtime.

Uses the HailoRT 4.23 public InferModel and InferVStreams APIs. HEF must expose one
NHWC RGB image input and one HAILO_NMS_BY_CLASS output. No raw-head decoding,
Torch, model download or Hailo runtime installation occurs here.
"""
from contextlib import ExitStack
from pathlib import Path
import queue
import sys
import time

import cv2
import numpy as np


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


class HailoDetector:
    """Context-managed synchronous detector, finite 10-second stream timeouts.

    ``detect`` returns image-space xyxy, score and zero-based HEF class index.
    Callers should use a drone-trained HEF; class names are not embedded in the
    native output. The downstream sky tracker currently consumes boxes/scores.
    """
    backend = 'hailo'

    def __init__(self, hef, *, classes=None, runtime=None, inflight=0):
        if not isinstance(inflight,int) or not 0 <= inflight <= 16:
            raise ValueError('Hailo inflight must be an integer within [0,16]')
        self.inflight = inflight
        self.path = str(hef)
        self.selected_classes = None if classes is None else tuple(classes)
        self._runtime = runtime
        self._stack = None
        self._pipeline = None

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError('Hailo detector is already open')
        if not Path(self.path).is_file():
            raise ValueError('HEF file does not exist')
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
        except BaseException:
            self.close()
            raise

    def detect(self, frame, threshold=.05):
        if self._pipeline is None:
            raise RuntimeError('Open HailoDetector as a context manager before detecting')
        data = prepare_rgb(frame, self.target)
        outputs = self._pipeline.infer({self.input_name: data})
        if self.output_name not in outputs:
            raise ValueError('Hailo inference did not return the configured NMS output')
        return decode_nms(outputs[self.output_name], (frame.shape[1],frame.shape[0]),
                          self.target, threshold, self.class_count, self.selected_classes)

    def stream(self, frames, threshold=.05):
        """Bounded ordered inference; buffers remain owned through consumer use.

        Device callbacks only enqueue completion. Out-of-order completion never
        changes video frame order. All outstanding jobs are fenced on failure
        or early consumer exit before the caller closes the device.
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
                frame.detections = decode_nms(raw,(frame.image.shape[1],frame.image.shape[0]),
                                             self.target,threshold,self.class_count,self.selected_classes)
                frame.detector_ms = (finished-started + time.perf_counter()-before)*1000
                yield frame
                del pending[index]
                free.append(slot)
        finally:
            errors = []
            deadline = time.perf_counter()+10
            for slot in self._slots:
                if slot['job'] is not None:
                    try:
                        slot['job'].wait(max(1,int((deadline-time.perf_counter())*1000)))
                    except Exception as exc:
                        errors.append(str(exc))
                    slot['job'] = None
            if errors and sys.exc_info()[0] is None:
                raise RuntimeError('Hailo job cleanup failed: '+'; '.join(errors))

    def metadata(self):
        return {'backend': self.backend, 'input_width': self.target[0],
                'input_height': self.target[1], 'hef_classes': self.class_count,
                'selected_classes': self.selected_classes,
                'inference': 'asynchronous' if self.inflight else 'synchronous', 'inflight': self.inflight,
                'input_color': 'RGB', 'input_type': 'uint8', 'nms': 'HEF by-class'}

    def close(self):
        if self._stack is not None:
            stack, self._stack = self._stack, None
            self._pipeline = None
            errors = []
            deadline = time.perf_counter()+10
            try:
                for slot in getattr(self,'_slots',[]):
                    if slot['job'] is not None:
                        try:
                            slot['job'].wait(max(1,int((deadline-time.perf_counter())*1000)))
                        except Exception as exc:
                            errors.append(str(exc))
                        slot['job'] = None
            finally:
                stack.close()
            if errors:
                raise RuntimeError('Hailo job cleanup failed: '+'; '.join(errors))

    def __exit__(self, *_):
        self.close()
