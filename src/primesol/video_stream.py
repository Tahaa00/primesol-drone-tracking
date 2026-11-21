"""Owned video frames with original dimensions; optional bounded FFmpeg pipe."""
from dataclasses import dataclass, field
import os
import select
import shutil
import subprocess
import threading
import time

import numpy as np


@dataclass
class VideoFrame:
    image: np.ndarray
    started: float
    decoded: float
    detections: np.ndarray | None = None
    detector_ms: float = 0.0
    # The packet is created as soon as the full image has been read, before
    # the Hailo stream can queue it behind other inference requests.
    time_got_frame: float = field(default_factory=lambda: time.time())


class VideoFrames:
    """Read full-resolution BGR frames, keeping the existing OpenCV metadata.

    FFmpeg performs decoding in its own process; only one frame is read at a
    time. No resize or coordinate transformation is applied. ``max_frames``
    bounds previews before inference submission. Each returned array is owned.
    """
    DIAGNOSTIC_LIMIT = 16*1024
    def __init__(self, cap, path, width, height, backend='opencv', max_frames=0):
        self.cap, self.path = cap, str(path)
        self.width, self.height, self.backend = width, height, backend
        self.max_frames, self.count = max_frames, 0
        self.process = None
        self.errors = bytearray()
        self._error_lock = threading.Lock()
        self._error_stop = threading.Event()
        self._error_thread = None

    def __enter__(self):
        if self.backend == 'ffmpeg':
            binary = shutil.which('ffmpeg')
            if not binary:
                raise RuntimeError('FFmpeg decoder requested but ffmpeg is not installed')
            command = [binary,'-nostdin','-hide_banner','-loglevel','error','-threads','2',
                       '-i',self.path,'-map','0:v:0','-an','-sn','-dn','-fps_mode','passthrough',
                       '-f','rawvideo','-pix_fmt','bgr24','pipe:1']
            try:
                self.process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
                self._error_thread = threading.Thread(target=self._drain_errors,daemon=True,
                                                      name='primesol-ffmpeg-stderr')
                self._error_thread.start()
            except BaseException as exc:
                self.__exit__(type(exc),exc,exc.__traceback__)
                raise
        elif self.backend != 'opencv':
            raise ValueError('Unsupported video decoder')
        return self

    def _drain_errors(self):
        # A PIPE avoids unbounded diagnostic files; always drain it so an error
        # burst cannot block FFmpeg before it writes/finishes its stdout frame.
        pipe = self.process.stderr
        while not self._error_stop.is_set():
            try:
                if not select.select([pipe],[],[],.1)[0]:
                    continue
                chunk = os.read(pipe.fileno(),4096)
            except (OSError,ValueError):
                return
            if not chunk:
                return
            with self._error_lock:
                self.errors.extend(chunk)
                if len(self.errors)>self.DIAGNOSTIC_LIMIT:
                    del self.errors[:-self.DIAGNOSTIC_LIMIT]

    def _error_detail(self):
        # The child has exited; normally its pipe is already at EOF. A descendant
        # may still hold stderr, so this join is bounded as well.
        if self._error_thread is not None and self._error_thread.ident is not None:
            self._error_thread.join(timeout=.5)
        with self._error_lock:
            return bytes(self.errors[-2000:]).decode(errors='replace')

    def __iter__(self):
        return self

    def __next__(self):
        if self.max_frames and self.count >= self.max_frames:
            raise StopIteration
        start = time.perf_counter()
        if self.process is None:
            ok, image = self.cap.read()
            if not ok:
                raise StopIteration
        else:
            image = np.empty((self.height,self.width,3),np.uint8)
            buffer = memoryview(image).cast('B')
            offset = 0
            deadline = start+10
            while offset < len(buffer):
                remaining = deadline-time.perf_counter()
                if remaining <= 0 or not select.select([self.process.stdout],[],[],remaining)[0]:
                    raise TimeoutError('FFmpeg failed to deliver frame bytes within 10 seconds')
                count = self.process.stdout.readinto(buffer[offset:])
                if not count:
                    code = self.process.wait(timeout=10)
                    if code or offset:
                        detail = self._error_detail()
                        raise RuntimeError(f'FFmpeg failed or returned a partial frame: {detail}')
                    raise StopIteration
                offset += count
        self.count += 1
        return VideoFrame(image,start,time.perf_counter())

    def __exit__(self,exc_type=None,exc_value=None,traceback=None):
        errors = []
        try:
            if self.process is not None:
                # Closing stdout first releases a child blocked on its next frame.
                try:
                    self.process.stdout.close()
                except Exception as exc:
                    errors.append(str(exc))
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=3)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            self._error_stop.set()
            if self._error_thread is not None and self._error_thread.ident is not None:
                self._error_thread.join(timeout=.5)
                if self._error_thread.is_alive():
                    errors.append('FFmpeg diagnostic reader did not stop')
            pipe = getattr(self.process,'stderr',None)
            if pipe is not None:
                try:
                    pipe.close()
                except Exception as exc:
                    errors.append(str(exc))
        if errors:
            cleanup = RuntimeError('FFmpeg cleanup failed: '+'; '.join(errors))
            if exc_value is None:
                raise cleanup
            exc_value.add_note(str(cleanup))
