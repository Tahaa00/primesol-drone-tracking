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
        # Different FFmpeg/OpenCV YUV-to-BGR kernels can round one level apart.
        np.testing.assert_allclose(frame.image,image,rtol=0,atol=1)
        assert frame.image.flags.owndata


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


def test_ffmpeg_diagnostics_are_bounded_while_large_stderr_is_drained(monkeypatch):
    import os
    import primesol.video_stream as module
    original=subprocess.Popen
    def noisy(command,**kwargs):
        script="import sys; sys.stderr.buffer.write(b'A'*(2*1024*1024)+b'TAIL_FAILURE'); sys.exit(1)"
        return original([sys.executable,'-c',script],**kwargs)
    monkeypatch.setattr(module.shutil,'which',lambda name:'/fake/ffmpeg')
    monkeypatch.setattr(module.subprocess,'Popen',noisy)
    frames=VideoFrames(None,'unused.mp4',10,10,'ffmpeg')
    with frames:
        with pytest.raises(RuntimeError,match='TAIL_FAILURE') as caught:
            next(frames)
        retained=(os.fstat(frames.errors.fileno()).st_size if hasattr(frames.errors,'fileno') else len(frames.errors))
        assert retained<=16*1024
        assert len(str(caught.value))<=2100
    assert frames.process.poll() is not None


def test_lossless_bgr_frames_preserve_exact_pixels_and_ownership(tmp_path):
    binary=shutil.which('ffmpeg')
    if not binary: pytest.skip('FFmpeg unavailable')
    images=np.random.default_rng(4).integers(0,256,(4,48,80,3),dtype=np.uint8)
    path=tmp_path/'lossless.mkv'
    subprocess.run([binary,'-v','error','-f','rawvideo','-pix_fmt','bgr24',
                    '-s','80x48','-r','20','-i','pipe:0','-an',
                    '-c:v','ffv1','-pix_fmt','bgr0',str(path)],
                   input=images.tobytes(),check=True,capture_output=True,timeout=10)
    with VideoFrames(None,path,80,48,'ffmpeg') as frames:
        actual=list(frames)
    assert len(actual)==len(images)
    for frame,expected in zip(actual,images):
        np.testing.assert_array_equal(frame.image,expected)
    actual[0].image[:]=0
    np.testing.assert_array_equal(actual[1].image,images[1])


def test_stderr_reader_stops_even_if_other_writer_holds_pipe(monkeypatch):
    import os
    import time
    from types import SimpleNamespace
    import primesol.video_stream as module
    read,write=os.pipe()
    pipe=os.fdopen(read,'rb',buffering=0)
    process=SimpleNamespace(stdout=SimpleNamespace(close=lambda:None),stderr=pipe,poll=lambda:0)
    monkeypatch.setattr(module.shutil,'which',lambda name:'/fake/ffmpeg')
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:process)
    frames=VideoFrames(None,'unused',10,10,'ffmpeg')
    start=time.monotonic()
    try:
        with frames: pass
        assert not frames._error_thread.is_alive()
        assert pipe.closed
        assert time.monotonic()-start<2
    finally:
        os.close(write)
        if not pipe.closed: pipe.close()


def test_frame_deadline_does_not_reset_for_trickling_bytes(monkeypatch):
    from types import SimpleNamespace
    import primesol.video_stream as module
    clock=iter([0,4,8,12])
    waits=[]
    def ready(read,write,error,timeout):
        waits.append(timeout)
        return read,[],[]
    frames=VideoFrames(None,'unused',1,1,'ffmpeg')
    frames.process=SimpleNamespace(stdout=SimpleNamespace(readinto=lambda buffer:1))
    monkeypatch.setattr(module.time,'perf_counter',lambda:next(clock))
    monkeypatch.setattr(module.select,'select',ready)
    with pytest.raises(TimeoutError,match='10 seconds'):
        next(frames)
    assert waits==[6,2]


def test_cleanup_does_not_mask_primary_error_if_stderr_close_fails():
    from types import SimpleNamespace
    def broken_close(): raise OSError('stderr close failed')
    frames=VideoFrames(None,'unused',1,1)
    frames.process=SimpleNamespace(stdout=SimpleNamespace(close=lambda:None),poll=lambda:0,
                                   stderr=SimpleNamespace(close=broken_close))
    primary=ValueError('original inference error')
    frames.__exit__(ValueError,primary,None)
    assert primary.__notes__==['FFmpeg cleanup failed: stderr close failed']
    with pytest.raises(RuntimeError,match='stderr close failed'):
        frames.__exit__()


def test_decoder_kill_after_timeout_remains_bounded_and_preserves_primary():
    from types import SimpleNamespace
    events=[]
    def bad_close(): raise OSError('stdout close failed')
    class Process:
        stdout=SimpleNamespace(close=bad_close)
        stderr=SimpleNamespace(close=lambda:events.append('stderr closed'))
        def poll(self): return None
        def terminate(self): events.append('terminate')
        def kill(self): events.append('kill')
        def wait(self,timeout):
            events.append(('wait',timeout))
            raise subprocess.TimeoutExpired('fake ffmpeg',timeout)
    frames=VideoFrames(None,'unused',1,1)
    frames.process=Process()
    primary=ValueError('original')
    frames.__exit__(ValueError,primary,None)
    assert events==['terminate',('wait',3),'kill',('wait',3),'stderr closed']
    assert 'stdout close failed' in primary.__notes__[0]
    assert '3 seconds' in primary.__notes__[0]
