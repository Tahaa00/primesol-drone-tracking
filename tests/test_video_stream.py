"""Full-resolution FFmpeg decoding and truncation behavior at the process boundary."""
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from primesol.video_stream import VideoFrames


def test_ffmpeg_keeps_original_frame_shape_order_and_pixels(tmp_path):
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg unavailable')
    path=tmp_path/'video.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),20,(80,48))
    assert writer.isOpened()
    for value in [20,70,120,170]: writer.write(np.full((48,80,3),value,np.uint8))
    writer.release()
    cap=cv2.VideoCapture(str(path)); expected=[]
    while True:
        ok,image=cap.read()
        if not ok: break
        expected.append(image)
    cap.release()
    cap=cv2.VideoCapture(str(path))
    try:
        with VideoFrames(cap,path,80,48,'ffmpeg') as frames:
            actual=list(frames)
    finally: cap.release()
    assert len(actual)==4
    for frame,image in zip(actual,expected):
        assert frame.image.shape==(48,80,3)
        np.testing.assert_array_equal(frame.image,image)


def test_ffmpeg_partial_frame_is_an_error_and_process_is_reaped(monkeypatch):
    import primesol.video_stream as module
    original=subprocess.Popen
    def truncated(command,**kwargs):
        return original([sys.executable,'-c',"import sys; sys.stdout.buffer.write(bytes(100))"],**kwargs)
    monkeypatch.setattr(module.shutil,'which',lambda name:'/fake/ffmpeg')
    monkeypatch.setattr(module.subprocess,'Popen',truncated)
    frames=VideoFrames(None,'unused.mp4',10,10,'ffmpeg')
    with pytest.raises(RuntimeError,match='partial frame'):
        with frames:
            next(frames)
    assert frames.process.poll() is not None
    assert frames.process.stdout.closed


def test_preview_closes_pipe_before_waiting_for_decoder():
    from types import SimpleNamespace
    events=[]
    class Pipe:
        closed=False
        def close(self): self.closed=True; events.append('pipe closed')
    pipe=Pipe()
    class Process:
        stdout=pipe
        def poll(self): return None
        def terminate(self): events.append('terminated')
        def wait(self,timeout):
            assert pipe.closed  # otherwise FFmpeg can block flushing output
            events.append('waited')
    frames=VideoFrames(None,'unused.mp4',10,10)
    frames.process=Process()
    frames.__exit__()
    assert events==['pipe closed','terminated','waited']
