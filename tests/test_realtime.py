"""Causal output is a flushed immutable prefix, including empty frames and EOF."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'scripts'),
               str(Path(__file__).resolve().parents[1]/'src')]
from eval_realtime import replay, choose
from eval_idlayer import IDENTITY
from primesol.skytrack import SkyTracker, TrackerConfig
from test_pipeline import fixture_cache, fixture_video
from run_pipeline import run_pipeline, main


def prefixes(path):
    return [','.join(row.split(',')[:6]) for row in path.read_text().splitlines()]


def causal_cache(n=90):
    # Short false birth, weak/missing measurements, long-lived ID, re-entry.
    boxes, scores, indices = [], [], []
    for i in range(1, n+1):
        if i < 33 or i > 40:
            boxes.append([100+i*.7,100,120+i*.7,120]); scores.append(.9 if i % 7 else .2); indices.append(i)
        if 6 <= i <= 11 or 55 <= i <= 62:
            boxes.append([400,200,420,220]); scores.append(.9); indices.append(i)
    return dict(frames=np.arange(1,n+1), boxes=np.array(boxes), scores=np.array(scores),
                frame_index=np.array(indices), fps=np.array(30.),width=np.array(1000),height=np.array(500))


@pytest.mark.parametrize('gate', [0,1,2,3,4,5,6,8,10])
@pytest.mark.parametrize('bridge,velocity', [(False,False),(True,False),(False,True),(True,True)])
def test_cache_prefix_is_byte_identical_in_first_six_columns(tmp_path, gate, bridge, velocity):
    data = causal_cache()
    cfg = TrackerConfig(realtime=True, output_min_support_frames=gate,
                        reentry_motion_bridge=bridge, active_velocity_evidence=velocity)
    full = tmp_path/'full.txt'
    replay(data, full, cfg)
    for k in [1,2,3,6,10,11,12,32,40,45,62,89]:
        prefix = tmp_path/'prefix.txt'
        replay(data, prefix, cfg, limit=k)
        assert prefixes(prefix) == [r for r in prefixes(full) if int(r.split(',')[0]) <= k]


@pytest.mark.parametrize('backfill,guard', [(True,'off'),(False,'on'),(True,'on')])
def test_realtime_suppresses_tentative_backfill_and_eof(tmp_path, backfill, guard):
    cfg = TrackerConfig(realtime=True, backfill=backfill, birth_guard=guard, output_min_support_s=.25)
    full = tmp_path/'full.txt'
    data = causal_cache()
    replay(data, full, cfg)
    for k in [2,10,20,40,65]:
        prefix = tmp_path/'prefix.txt'
        replay(data, prefix, cfg, limit=k)
        assert prefixes(prefix) == [r for r in prefixes(full) if int(r.split(',')[0]) <= k]


def test_support_is_measured_not_age_and_never_released_retroactively():
    cfg = TrackerConfig(confirm_s=0, realtime=True, output_min_support_frames=3)
    tracker = SkyTracker(30,1000,500,cfg)
    box = np.array([[100,100,120,120,.9]])
    assert tracker.step(box, IDENTITY) == []
    assert tracker.step(np.empty((0,5)), IDENTITY) == []
    assert tracker.step(box, IDENTITY) == []
    assert [t.frame for t in tracker.step(box, IDENTITY)] == [4]
    assert not tracker.pending_output_frames()
    assert tracker._output_support[1] == [3,None]


def test_seconds_and_frame_gates_are_equivalent(tmp_path):
    data = causal_cache()
    for n in [0,1,3,10,23]:
        frames, seconds = tmp_path/'frames.txt', tmp_path/'seconds.txt'
        replay(data,frames,TrackerConfig(realtime=True,output_min_support_frames=n))
        replay(data,seconds,TrackerConfig(realtime=True,output_min_support_s=n/30))
        assert prefixes(frames) == prefixes(seconds)


@pytest.mark.parametrize('streaming', [False,True])
def test_frame_written_and_visible_before_next_frame_is_read(tmp_path, monkeypatch, streaming):
    import run_pipeline as module
    source = fixture_video(tmp_path)
    output = tmp_path/'detection.txt'
    actual_frames = module.VideoFrames
    count = 0

    class CheckedFrames(actual_frames):
        def __next__(self):
            nonlocal count
            if count:
                rows = prefixes(output)
                assert {int(r.split(',')[0]) for r in rows} == set(range(1,count+1))
                # The bytes already exposed cannot change after another step.
                previous = output.read_bytes()
            packet = super().__next__()
            if count:
                assert output.read_bytes() == previous
            count += 1
            return packet

    monkeypatch.setattr(module, 'VideoFrames', CheckedFrames)

    class Detector:
        def detect(self, image, threshold):
            return np.array([[40,40,55,55,.9,0]])
        def metadata(self):
            return {'backend':'serial fixture'}

    detector = Detector()
    if streaming:
        def stream(frames, threshold):
            for packet in frames:
                packet.detections = detector.detect(packet.image,threshold)
                yield packet
        detector.stream = stream  # Same yield boundary as Hailo sync/inflight1.
    result = run_pipeline(source, detector=detector, realtime='on',output_min_support_s=.15)
    assert result['detection_txt']['delayed_frames'] == 0
    assert count == 12
    assert sorted(p.name for p in tmp_path.iterdir()) == ['detection.txt','source.mp4']


def test_cli_realtime_flags(tmp_path):
    main(['--source',str(fixture_video(tmp_path)), '--cache',str(fixture_cache(tmp_path)),
          '--realtime','on','--output-min-support-frames','3','--output-min-support-s','.1'])
    assert (tmp_path/'detection.txt').is_file()


@pytest.mark.parametrize('kwargs', [dict(realtime='on'),dict(output_min_support_frames=-1),
    dict(realtime=True,output_min_support_frames=1.5),dict(realtime=True,output_min_support_frames=True),
    dict(output_min_support_frames=1)])
def test_invalid_realtime_settings(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)


def test_lovo_choice_ignores_held_out_scores():
    def row(label, a, b, held):
        return dict(label=label,scores={name:dict(idtp=tp,idfp=100-tp,idfn=100-tp)
                                     for name,tp in zip(['a','b','held'],[a,b,held])})
    first, second = row('first',80,80,100),row('second',85,85,0)
    assert choose([first,second],['a','b'])['label'] == 'second'
    second['scores']['held']['idtp'] = 100000
    assert choose([first,second],['a','b'])['label'] == 'second'
    assert choose([first,first],['a','b']) is first


@pytest.mark.parametrize('inflight', [0,1])
def test_native_hailo_stream_flushes_before_next_read(tmp_path, monkeypatch, inflight):
    import run_pipeline as module
    from primesol.hailo_detect import HailoDetector
    from test_hailo_detect import fake_runtime, async_runtime
    from types import SimpleNamespace
    source = fixture_video(tmp_path)
    output = tmp_path/'detection.txt'
    actual_frames = module.VideoFrames

    class CheckedFrames(actual_frames):
        def __next__(self):
            if self.count:
                assert {int(r.split(',')[0]) for r in prefixes(output)} == set(range(1,self.count+1))
            return super().__next__()

    monkeypatch.setattr(module,'VideoFrames',CheckedFrames)
    hef = tmp_path/'test.hef'
    hef.touch()
    runtime = fake_runtime([]) if not inflight else async_runtime([])
    if inflight:
        original = runtime.VDevice.create_infer_model
        def create_model(device, path):
            model = original(device, path)
            configured = model.configure()
            def immediate(bindings, callback):
                callback(completion_info=SimpleNamespace(exception=None))
                return SimpleNamespace(wait=lambda timeout: None)
            configured.run_async = immediate
            return model
        runtime.VDevice.create_infer_model = create_model
    with HailoDetector(hef,runtime=runtime,inflight=inflight) as detector:
        result = run_pipeline(source,detector=detector,realtime='on',output_min_support_frames=3)
    assert result['detection_txt']['delayed_frames'] == 0


@pytest.mark.parametrize('flags,expected', [([],2),(['--hailo-inflight','4'],4),(['--hailo-sync'],0)])
def test_realtime_cli_defaults_to_two_inflight(tmp_path, monkeypatch, flags, expected):
    import primesol.hailo_detect as adapter
    seen = []
    class Detector:
        def __init__(self,*args,**kwargs):
            seen.append(kwargs['inflight'])
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def detect(self,image,threshold):
            return np.empty((0,6))
        def metadata(self):
            return {}
    monkeypatch.setattr(adapter,'HailoDetector',Detector)
    main(['--source',str(fixture_video(tmp_path)),'--hef','fixture.hef','--realtime','on',*flags])
    assert seen == [expected]


def test_realtime_failure_leaves_only_flushed_completed_prefix(tmp_path):
    class Detector:
        count = 0
        def detect(self,image,threshold):
            self.count += 1
            if self.count == 4:
                raise RuntimeError('device failure')
            return np.empty((0,6))
        def metadata(self):
            return {}
    source = fixture_video(tmp_path)
    with pytest.raises(RuntimeError,match='device failure'):
        run_pipeline(source,detector=Detector(),realtime='on')
    assert [int(r.split(',')[0]) for r in prefixes(tmp_path/'detection.txt')] == [1,2,3]
    assert not list(tmp_path.glob('*.partial'))
