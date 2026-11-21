"""Hailo adapter geometry, native NMS and lifecycle without hardware/runtime."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from primesol.hailo_detect import HailoDetector, decode_nms, geometry, prepare_rgb


def test_rgb_letterbox_rounding_and_padding():
    image = np.full((5, 9, 3), [10, 20, 30], np.uint8)
    data = prepare_rgb(image, (12, 12))
    rw, rh, left, top = geometry((9,5), (12,12))
    assert (rw,rh,left,top) == (12,7,0,2)
    assert data.shape == (1,12,12,3)
    assert data.dtype == np.uint8 and data.flags.c_contiguous
    np.testing.assert_array_equal(data[0,top,left], [30,20,10])
    assert np.all(data[0,:top] == 114)
    assert np.all(data[0,top+rh:] == 114)


def test_nms_unletterbox_keeps_score_class_and_clips():
    # 200x100 -> 100x100 with 25px top/bottom padding.
    output = [[np.array([[.35,.1,.65,.8,.7]]),
               np.array([[.2,-.1,.8,1.1,.9], [0,0,.2,1,.8],
                         [.3,.3,.5,.5,.01], [.3,.3,.5,.5,np.nan]])]]
    result = decode_nms(output, (200,100), (100,100), .05, 2)
    np.testing.assert_allclose(result[0], [20,20,160,80,.7,0],atol=1e-5)
    np.testing.assert_allclose(result[1], [0,0,200,100,.9,1],atol=1e-5)
    assert len(result) == 2  # padding-only, weak and nonfinite rows excluded
    selected = decode_nms(output, (200,100), (100,100), .05, 2, [1])
    assert len(selected) == 1 and selected[0,5] == 1


def test_nms_rounded_inverse_is_exact_for_known_box():
    source,target = (917,513),(640,640)
    rw,rh,left,top=geometry(source,target)
    box=np.array([37.,21.,850.,501.])
    net=(box*np.array([rw/source[0],rh/source[1]]*2)+[left,top,left,top])/np.array([640]*4)
    result=decode_nms([[np.array([[net[1],net[0],net[3],net[2],.8]])]],source,target,.05,1)
    np.testing.assert_allclose(result[0,:4],box,atol=1e-4)


@pytest.mark.parametrize('output,count', [([],1), ([[[],[]]],1), ([[np.zeros((2,4))]],1)])
def test_bad_nms_shape_rejected(output,count):
    with pytest.raises(ValueError):
        decode_nms(output,(100,100),(100,100),.05,count)


def test_empty_nms_and_bad_class_selection():
    assert decode_nms([[[],[],[]]],(100,100),(100,100),.05,3).shape == (0,6)
    with pytest.raises(ValueError,match='class index'):
        decode_nms([[[]]],(100,100),(100,100),.05,1,[1])


def fake_runtime(events, *, output=None, fail=None, order='HAILO_NMS_BY_CLASS', input_shape=(12,16,3)):
    inp=NS(name='pixels',shape=input_shape,format=NS(order='NHWC'))
    out=NS(name='nms',format=NS(order=order),nms_shape=NS(number_of_classes=3))
    hef=NS(get_input_vstream_infos=lambda:[inp],get_output_vstream_infos=lambda:[out])
    @contextmanager
    def lifetime(name):
        events.append('enter '+name)
        try:
            yield group if name=='device' else pipeline if name=='streams' else None
        finally:
            events.append('exit '+name)
    def make(group,**kwargs):
        assert kwargs['timeout_ms']==10000
        events.append(kwargs['format_type'])
        return kwargs
    def infer(data):
        events.append(('infer',data['pixels'].shape))
        assert data['pixels'].dtype == np.uint8
        if fail=='infer': raise RuntimeError('inference failed')
        return {'nms': output if output is not None else [[[],[],np.array([[.2,.2,.8,.8,.9]])]]}
    pipeline=NS(infer=infer)
    network=NS(activate=lambda params:lifetime('activate'),create_params=lambda:None)
    def configure(*args):
        if fail=='configure': raise RuntimeError('configure failed')
        return [network]
    group=NS(configure=configure)
    return NS(HEF=lambda path:hef,VDevice=lambda:lifetime('device'),
              ConfigureParams=NS(create_from_hef=lambda *a,**k:None),
              HailoStreamInterface=NS(PCIe='pcie'),FormatType=NS(UINT8='uint8',FLOAT32='float32'),
              InputVStreamParams=NS(make=make),OutputVStreamParams=NS(make=make),
              InferVStreams=lambda *a,**k:lifetime('streams'))


def test_fake_runtime_dynamic_shape_class_and_handle_cleanup(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    detector=HailoDetector(hef,runtime=fake_runtime(events),classes=[2])
    with detector:
        result=detector.detect(np.zeros((30,40,3),np.uint8))
        assert result.shape == (1,6) and result[0,5]==2
        assert detector.metadata()['hef_classes']==3
        assert detector.metadata()['input_width']==16
    assert ('infer',(1,12,16,3)) in events
    assert events[-3:]==['exit activate','exit streams','exit device']
    with pytest.raises(RuntimeError,match='context manager'):
        detector.detect(np.zeros((30,40,3),np.uint8))


@pytest.mark.parametrize('failure', ['configure','infer'])
def test_runtime_failure_releases_owned_resources(tmp_path,failure):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    with pytest.raises(RuntimeError,match='failed'):
        with HailoDetector(hef,runtime=fake_runtime(events,fail=failure)) as detector:
            detector.detect(np.zeros((30,40,3),np.uint8))
    assert events[-1]=='exit device'
    if failure=='infer': assert 'exit streams' in events


def test_raw_head_hef_rejected_before_device_open(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    with pytest.raises(ValueError,match='raw YOLO heads'):
        with HailoDetector(hef,runtime=fake_runtime(events,order='NHWC')): pass
    assert not events


def async_runtime(events, fail=False, wait_state=None):
    """Complete each pair in reverse order; expose buffer ownership bugs."""
    runtime=fake_runtime(events)
    waiting=[]
    configured_jobs=[]
    class Job:
        def __init__(self):
            self.waited=False
            if wait_state is not None: wait_state.setdefault('jobs',[]).append(self)
        def wait(self,timeout):
            if wait_state is not None and not wait_state['complete']:
                events.append('wait failed')
                raise TimeoutError('job still owns buffers')
            self.waited=True; events.append('job fenced')
    class Binding:
        def input(self): return self
        def output(self,name): return self
        def set_buffer(self,data): self.data=data
        def get_buffer(self):
            # Native per-class output with no batch dimension.
            score=float(self.data[0,0,0])/255
            return [[],[],np.array([[.2,.2,.8,.8,score]])]
    class Configured:
        def create_bindings(self,**kwargs): return Binding()
        def wait_for_async_ready(self,**kwargs): pass
        def run_async(self,bindings,callback):
            job=Job(); configured_jobs.append(job)
            waiting.append((callback,job))
            if len(waiting)==2:
                pair=list(reversed(waiting)); waiting.clear()
                for cb,j in pair: cb(completion_info=NS(exception=RuntimeError('async failed') if fail else None))
            return job
        def shutdown(self):
            events.append('shutdown requested')
            if wait_state is not None and wait_state.get('shutdown_completes'):
                wait_state['complete']=True
        def __enter__(self): events.append('async configured'); return self
        def __exit__(self,*args):
            assert all(job.waited for job in configured_jobs)
            events.append('async closed')
    configured=Configured()
    class Model:
        def set_batch_size(self,size): pass
        def input(self): return self
        def output(self,name): return self
        def set_format_type(self,type): pass
        shape=(3,5,10)
        def configure(self): return configured
    class Device:
        @staticmethod
        def create_params(): return NS()
        def __init__(self,*args): pass
        def __enter__(self): return self
        def __exit__(self,*args): events.append('device closed')
        def create_infer_model(self,path): return Model()
    runtime.VDevice=Device
    runtime.HailoSchedulingAlgorithm=NS(ROUND_ROBIN='round robin')
    return runtime


def packets(count):
    from primesol.video_stream import VideoFrame
    return [VideoFrame(np.full((12,16,3),50+i*30,np.uint8),float(i),float(i)+.01) for i in range(count)]


def test_async_out_of_order_callbacks_keep_frame_order_and_scores(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    with HailoDetector(hef,runtime=async_runtime(events),inflight=2) as detector:
        frames=list(detector.stream(packets(4)))
    assert [int(f.image[0,0,0]) for f in frames]==[50,80,110,140]
    np.testing.assert_allclose([f.detections[0,4] for f in frames],np.array([50,80,110,140])/255)
    assert all(f.detections[0,5]==2 for f in frames)
    assert events[-2:]==['async closed','device closed']


def test_async_consumer_close_fences_pending_job_before_device_close(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    with HailoDetector(hef,runtime=async_runtime(events),inflight=2) as detector:
        stream=detector.stream(packets(4))
        next(stream)
        stream.close()
    assert events.count('job fenced')==2
    assert events[-2:]==['async closed','device closed']


def test_async_callback_error_fences_all_submitted_jobs(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    with pytest.raises(RuntimeError,match='async failed'):
        with HailoDetector(hef,runtime=async_runtime(events,fail=True),inflight=2) as detector:
            list(detector.stream(packets(2)))
    assert events.count('job fenced')==2
    assert events[-2:]==['async closed','device closed']


def test_failed_wait_keeps_job_until_close_can_confirm_completion(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    state={'complete':False}
    detector=HailoDetector(hef,runtime=async_runtime(events,wait_state=state),inflight=2)
    detector.__enter__()
    try:
        with pytest.raises(TimeoutError,match='still owns buffers'):
            next(detector.stream(packets(2)))
        assert all(slot['job'] is not None for slot in detector._slots)
        assert 'async closed' not in events
        with pytest.raises(RuntimeError,match='cleanup must finish'):
            next(detector.stream(packets(2)))
        state['complete']=True
        detector.close()
        assert all(slot['job'] is None for slot in detector._slots)
        assert events[-2:]==['async closed','device closed']
    finally:
        state['complete']=True
        for job in state['jobs']: job.wait(1)
        detector.close()


def test_failed_fence_preserves_primary_error_and_retains_owner(tmp_path):
    import gc
    import weakref
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    state={'complete':False}
    def fail_and_drop():
        detector=HailoDetector(hef,runtime=async_runtime(events,fail=True,wait_state=state),inflight=2)
        with pytest.raises(RuntimeError,match='async failed') as caught:
            with detector:
                list(detector.stream(packets(2)))
        assert any('retained' in note for note in getattr(caught.value,'__notes__',[]))
        return (weakref.ref(detector),weakref.ref(detector._slots[0]['data']),
                weakref.ref(detector._configured))
    owner=buffer=None
    try:
        owner,buffer,context=fail_and_drop()
        gc.collect()
        assert owner() is not None and buffer() is not None and context() is not None
        assert owner()._stack is not None
        assert 'async closed' not in events and 'device closed' not in events
        with pytest.raises(RuntimeError,match='cleanup'):
            with HailoDetector(hef,runtime=async_runtime([]),inflight=2): pass
        state['complete']=True
        owner().close()
        assert events[-2:]==['async closed','device closed']
    finally:
        state['complete']=True
        for job in state.get('jobs',[]): job.wait(1)
        if owner is not None and owner() is not None: owner().close()


def test_shutdown_completion_is_fenced_before_context_release(tmp_path):
    hef=tmp_path/'test.hef'; hef.touch(); events=[]
    state={'complete':False,'shutdown_completes':True}
    detector=HailoDetector(hef,runtime=async_runtime(events,wait_state=state),inflight=2)
    try:
        with pytest.raises(TimeoutError,match='still owns buffers'):
            with detector:
                next(detector.stream(packets(2)))
        assert 'shutdown requested' in events
        assert events.index('shutdown requested')<events.index('job fenced')<events.index('async closed')
    finally:
        state['complete']=True
        for job in state.get('jobs',[]): job.wait(1)
        detector.close()


def test_fence_budget_is_shared_and_allows_native_double_timeout(monkeypatch):
    import primesol.hailo_detect as module
    elapsed=[0.0]
    timeouts=[]
    class SlowJob:
        def wait(self,timeout):
            timeouts.append(timeout)
            elapsed[0]+=2*timeout/1000
            raise TimeoutError('not complete')
    detector=object.__new__(HailoDetector)
    detector._slots=[{'job':SlowJob()} for _ in range(4)]
    monkeypatch.setattr(module.time,'perf_counter',lambda:elapsed[0])
    errors=detector._fence_jobs(10)
    assert len(errors)==4
    assert timeouts==[5000]
    assert elapsed[0]==10
    assert all(slot['job'] is not None for slot in detector._slots)


def test_hef_bound_calibration_monotonic_filter_and_default(tmp_path):
    import hashlib
    import json
    from primesol.hailo_detect import ScoreCalibration
    hef=tmp_path/'model.hef';hef.write_bytes(b'one HEF')
    config={'version':1,'method':'logistic_logit','a':1.,'b':2.,
            'hef_sha256':hashlib.sha256(hef.read_bytes()).hexdigest()}
    path=tmp_path/'scores.json';path.write_text(json.dumps(config))
    remap=ScoreCalibration(path,hef)
    x=np.linspace(0,1,100)
    assert np.all(np.diff(remap(x)) >= 0) and np.all((remap(x)>=0)&(remap(x)<=1))
    raw=[[np.array([[.1,.1,.3,.3,.35],[.4,.4,.6,.6,.01]])]]
    plain=HailoDetector(hef)
    calibrated=HailoDetector(hef,score_calibration=path)
    assert len(plain._decode(raw,(100,100),(100,100),.5,1))==0
    result=calibrated._decode(raw,(100,100),(100,100),.5,1)
    assert len(result)==1 and result[0,4] > .5
    np.testing.assert_allclose(result[0,:4],[10,10,30,30],atol=1e-5)
    assert result[0,5]==0
    hef.write_bytes(b'another HEF')
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        HailoDetector(hef,score_calibration=path)
    config['hef_sha256']=hashlib.sha256(hef.read_bytes()).hexdigest()
    config['a']=-1;path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='monotonic'):
        ScoreCalibration(path,hef)
