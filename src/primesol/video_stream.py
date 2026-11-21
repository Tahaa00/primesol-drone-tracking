"""Owned video frames with original dimensions; optional bounded FFmpeg pipe."""
from dataclasses import dataclass
import select
import shutil
import subprocess
import tempfile
import time

import numpy as np


@dataclass
class VideoFrame:
    image: np.ndarray
    started: float
    decoded: float
    detections: np.ndarray | None = None
    detector_ms: float = 0.0


class VideoFrames:
    """Read full-resolution BGR frames, keeping the existing OpenCV metadata.

    FFmpeg performs decoding in its own process; only one frame is read at a
    time. No resize or coordinate transformation is applied. ``max_frames``
    bounds previews before inference submission. Each returned array is owned.
    """
    def __init__(self, cap, path, width, height, backend='opencv', max_frames=0):
        self.cap, self.path = cap, str(path)
        self.width, self.height, self.backend = width, height, backend
        self.max_frames, self.count = max_frames, 0
        self.process = self.errors = None

    def __enter__(self):
        if self.backend == 'ffmpeg':
            if not shutil.which('ffmpeg'):
                raise RuntimeError('FFmpeg decoder requested but ffmpeg is not installed')
            self.errors = tempfile.TemporaryFile()
            command = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','2',
                       '-i',self.path,'-map','0:v:0','-an','-sn','-dn','-vsync','0',
                       '-f','rawvideo','-pix_fmt','bgr24','pipe:1']
            try:
                self.process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=self.errors,bufsize=0)
            except BaseException:
                self.errors.close()
                self.errors = None
                raise
        elif self.backend != 'opencv':
            raise ValueError('Unsupported video decoder')
        return self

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
            while offset < len(buffer):
                if not select.select([self.process.stdout],[],[],10)[0]:
                    raise TimeoutError('FFmpeg failed to deliver frame bytes within 10 seconds')
                count = self.process.stdout.readinto(buffer[offset:])
                if not count:
                    code = self.process.wait(timeout=10)
                    if code or offset:
                        self.errors.seek(0)
                        detail = self.errors.read().decode(errors='replace')[-2000:]
                        raise RuntimeError(f'FFmpeg failed or returned a partial frame: {detail}')
                    raise StopIteration
                offset += count
        self.count += 1
        return VideoFrame(image,start,time.perf_counter())

    def __exit__(self,*_):
        if self.process is not None:
            # A preview can leave FFmpeg blocked writing its next frame. Closing
            # our read end lets its writer exit instead of waiting for a flush.
            self.process.stdout.close()
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=3)
        if self.errors is not None:
            self.errors.close()
