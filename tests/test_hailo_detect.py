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
