"""Exercise the complete video/track/output boundary without downloading weights."""
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_pipeline import main, run_pipeline
from eval_idlayer import replay_cache
from primesol.skytrack import TrackerConfig


def fixture_video(tmp_path, frames=12):
    path = tmp_path / 'source.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (160, 120))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((120, 160, 3), 100, np.uint8))
    writer.release()
    return path


def fixture_cache(tmp_path, n=12, width=160):
    path = tmp_path / 'cache.npz'
    np.savez(path, frames=np.arange(1, n+1), n_frames=np.array(n),
             boxes=np.tile([40.,40.,55.,55.], (n,1)), scores=np.ones(n)*.9,
             frame_index=np.arange(1,n+1), T=np.tile(np.eye(3)[:2], (n,1,1)),
             blind=np.zeros(n,bool), width=np.array(width),height=np.array(120),
             fps=np.array(20.),stab_ms=np.zeros(n))
    return path


def test_cached_pipeline_matches_existing_tracker_and_writes_no_video(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    output, baseline = tmp_path/'tracks.txt', tmp_path/'baseline.txt'
    before = set(tmp_path.iterdir())
    summary = run_pipeline(source, output, cache=cache)
    replay_cache(cache, baseline, TrackerConfig())
    assert output.read_bytes() == baseline.read_bytes()
    assert summary['rows'] > 0
    assert summary['frames'] == 12
    assert summary['cloud_enabled'] is False
    assert summary['cnn_enabled'] is False
    assert summary['mode'] == 'cached replay'
    assert 'render' not in summary['stage_ms'] and 'demo_size' not in summary
    assert all(len(line.split(',')) == 6 for line in output.read_text().splitlines())
    # Headless: only the MOT, its JSON sidecar and the replay baseline are new.
    assert set(tmp_path.iterdir()) - before == {output, output.with_suffix('.txt.json'), baseline}


@pytest.mark.parametrize('flag', [['--demo', 'radar.mp4'], ['--demo-height', '720']])
def test_cli_rejects_removed_demo_video_options(flag):
    with pytest.raises(SystemExit):
        main(['--source', 'video.mp4', '--out', 'tracks.txt', '--cache', 'cache.npz', *flag])


def test_bad_cache_cannot_replace_previous_output(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path, n=11)
    output = tmp_path/'tracks.txt'
    output.write_text('keep previous evidence\n')
    with pytest.raises(ValueError, match='longer'):
        run_pipeline(source, output, cache=cache)
    assert output.read_text() == 'keep previous evidence\n'
    assert not list(tmp_path.glob('*.partial'))


def test_scratch_cleanup_error_preserves_pipeline_failure_and_closes_decoder(tmp_path, monkeypatch):
    import run_pipeline as module
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path, n=11)
    output = tmp_path / 'tracks.txt'
    output.write_text('previous result\n')
    exits = []

    class Decoder(module.VideoFrames):
        def __exit__(self, exc_type, error, traceback):
            exits.append(error)
            return super().__exit__(exc_type, error, traceback)

    unlink = Path.unlink

    def refuse_scratch(path, *args, **kwargs):
        if path == tmp_path / 'tracks.txt.partial':
            raise PermissionError('scratch file is locked')
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(module, 'VideoFrames', Decoder)
    monkeypatch.setattr(Path, 'unlink', refuse_scratch)
    with pytest.raises(ValueError, match='longer') as failure:
        run_pipeline(source, output, cache=cache)

    assert exits == [failure.value]
    assert any('scratch file is locked' in note for note in failure.value.__notes__)
    assert output.read_text() == 'previous result\n'


def test_decoder_shutdown_failure_preserves_published_outputs(tmp_path, monkeypatch):
    import run_pipeline as module
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    output = tmp_path / 'tracks.txt'
    output.write_text('previous result\n')

    class Decoder(module.VideoFrames):
        def __exit__(self, *args):
            super().__exit__(*args)
            raise RuntimeError('decoder shutdown failed')

    monkeypatch.setattr(module, 'VideoFrames', Decoder)
    with pytest.raises(RuntimeError, match='decoder shutdown failed'):
        run_pipeline(source, output, cache=cache)

    assert output.read_text() == 'previous result\n'
    assert not list(tmp_path.glob('*.partial*'))


def test_cache_metadata_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match='dimensions'):
        run_pipeline(fixture_video(tmp_path), tmp_path/'tracks.txt', cache=fixture_cache(tmp_path,width=170))


def test_live_detector_to_cnn_to_tracker_and_gating(tmp_path):
    class Tensor:
        def __init__(self, value):
            self.value = np.array(value)
        def cpu(self):
            return self
        def numpy(self):
            return self.value
    class Model:
        calls = 0
        def predict(self, image, **kwargs):
            self.calls += 1
            assert kwargs['classes'] == [0]
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=Tensor([[40,40,55,55],[80,80,90,90]]), conf=Tensor([.9,.2])))]
    class CNN:
        calls = 0
        def score(self, frames, boxes, **kwargs):
            self.calls += 1
            assert len(frames) == 3
            assert len(boxes) == 1  # high confidence bypasses CNN
            return np.zeros(len(boxes))
    model, cnn = Model(), CNN()
    out = tmp_path/'live.txt'
    summary = run_pipeline(fixture_video(tmp_path), out, model=model, cnn=cnn, cnn_threshold=.5)
    assert model.calls == cnn.calls == 12
    assert summary['cnn_rejected'] == 12
    assert summary['predicted_ids'] == 1
    assert summary['mode'] == 'detector inference'


def test_cloud_option_runs_without_changing_output_format(tmp_path):
    out = tmp_path/'cloud.txt'
    summary = run_pipeline(fixture_video(tmp_path), out, cache=fixture_cache(tmp_path), cloud_enabled=True)
    assert summary['cloud_enabled'] is True
    assert all(len(line.split(',')) == 6 for line in out.read_text().splitlines())


def test_cli_rejects_options_without_required_inputs():
    with pytest.raises(SystemExit):
        main(['--source','video.mp4','--out','tracks.txt','--cache','cache.npz','--max-frames','-1'])


def test_hailo_inference_failure_preserves_output_and_removes_partial(tmp_path):
    class Detector:
        calls = 0
        def detect(self, image, threshold):
            self.calls += 1
            if self.calls == 5:
                raise RuntimeError('hardware inference failed')
            return np.array([[40,40,55,55,.9,3.]])
    output=tmp_path/'tracks.txt'
    output.write_text('existing result\n')
    with pytest.raises(RuntimeError,match='inference failed'):
        run_pipeline(fixture_video(tmp_path),output,detector=Detector())
    assert output.read_text()=='existing result\n'
    assert not list(tmp_path.glob('*.partial*'))


def test_hailo_detector_runs_through_stabilization_and_six_column_writer(tmp_path):
    class Detector:
        def detect(self,image,threshold):
            return np.array([[40,40,55,55,.9,3.]])
        def metadata(self):
            return {'backend':'hailo','hef_classes':4}
    output=tmp_path/'tracks.txt'
    summary=run_pipeline(fixture_video(tmp_path),output,detector=Detector())
    assert summary['device']=='hailo'
    assert summary['detector']['hef_classes']==4
    assert summary['rows']>0
    assert all(len(row.split(','))==6 for row in output.read_text().splitlines())


def test_early_decode_error_does_not_replace_previous_output(tmp_path,monkeypatch):
    import run_pipeline as module
    original=cv2.VideoCapture
    class Truncated:
        def __init__(self,path):
            self.cap=original(path); self.reads=0
        def isOpened(self): return self.cap.isOpened()
        def get(self,key): return self.cap.get(key)
        def read(self):
            self.reads+=1
            return (False,None) if self.reads>=5 else self.cap.read()
        def release(self): self.cap.release()
    class Model:
        def predict(self,image,**kwargs): return [SimpleNamespace(boxes=None)]
    source=fixture_video(tmp_path)
    output=tmp_path/'tracks.txt'; output.write_text('existing result\n')
    monkeypatch.setattr(module.cv2,'VideoCapture',Truncated)
    with pytest.raises(ValueError,match='ended early'):
        run_pipeline(source,output,model=Model())
    assert output.read_text()=='existing result\n'


def test_small_video_frame_count_hint_drift_is_tolerated(tmp_path,monkeypatch):
    import run_pipeline as module
    original=cv2.VideoCapture
    class Approximate:
        def __init__(self,path): self.cap=original(path)
        def isOpened(self): return self.cap.isOpened()
        def get(self,key): return 13 if key==cv2.CAP_PROP_FRAME_COUNT else self.cap.get(key)
        def read(self): return self.cap.read()
        def release(self): self.cap.release()
    class Model:
        def predict(self,image,**kwargs): return [SimpleNamespace(boxes=None)]
    source=fixture_video(tmp_path)
    monkeypatch.setattr(module.cv2,'VideoCapture',Approximate)
    summary=run_pipeline(source,tmp_path/'tracks.txt',model=Model())
    assert summary['frames']==12 and summary['source_frame_count_hint']==13


def test_cli_hef_context_released_when_pipeline_fails(monkeypatch):
    import run_pipeline as module
    import primesol.hailo_detect as adapter
    events=[]
    class Detector:
        def __init__(self,path,classes,inflight,score_calibration=None):
            assert score_calibration is None
            assert inflight==4
            assert path=='example.hef' and classes==[2]
        def __enter__(self): events.append('opened'); return self
        def __exit__(self,*args): events.append('closed')
    def failing(*args,**kwargs):
        assert kwargs['detector'] is not None
        raise RuntimeError('device failed')
    monkeypatch.setattr(adapter,'HailoDetector',Detector)
    monkeypatch.setattr(module,'run_pipeline',failing)
    with pytest.raises(SystemExit):
        main(['--source','video.mp4','--out','tracks.txt','--hef','example.hef','--hailo-class','2'])
    assert events==['opened','closed']


def test_cli_rejects_mixed_hef_and_cache():
    with pytest.raises(SystemExit):
        main(['--source','video.mp4','--out','tracks.txt','--hef','example.hef','--cache','cache.npz'])


@pytest.mark.parametrize('mode',['on','off'])
def test_cache_camera_mode_matches_evaluator_and_delivers_correct_transform(tmp_path,monkeypatch,mode):
    import run_pipeline as module
    from primesol.skytrack import SkyTracker
    source,cache=fixture_video(tmp_path),fixture_cache(tmp_path)
    with np.load(cache) as archive: data={k:archive[k] for k in archive.files}
    data['T'][:,0,2]=np.arange(12)*2.
    data['blind'][5]=True
    np.savez(cache,**data)
    seen=[]
    class ObservedTracker(SkyTracker):
        def step(self,dets,transform,blind):
            seen.append((transform.copy(),blind))
            return super().step(dets,transform,blind)
    monkeypatch.setattr(module,'SkyTracker',ObservedTracker)
    output,baseline=tmp_path/'tracks.txt',tmp_path/'baseline.txt'
    summary=run_pipeline(source,output,cache=cache,camera_correction=mode)
    replay_cache(cache,baseline,TrackerConfig(),camera_correction=mode=='on')
    assert output.read_bytes()==baseline.read_bytes()
    assert summary['camera_correction']==mode
    for i,(transform,blind) in enumerate(seen):
        np.testing.assert_array_equal(transform,data['T'][i] if mode=='on' else np.eye(3)[:2])
        assert blind==(bool(data['blind'][i]) if mode=='on' else False)


def test_camera_off_does_not_run_stabilizer(tmp_path,monkeypatch):
    import run_pipeline as module
    class ForbiddenMotion:
        def __init__(self,*args,**kwargs): raise AssertionError('CameraMotion should be bypassed')
    class Model:
        def predict(self,image,**kwargs): return [SimpleNamespace(boxes=None)]
    monkeypatch.setattr(module,'CameraMotion',ForbiddenMotion)
    summary=run_pipeline(fixture_video(tmp_path),tmp_path/'tracks.txt',model=Model())
    assert summary['camera_correction']=='off'
    assert summary['stage_ms']['stabilize']['mean']==0


def test_detection_dump_preserves_order_precision_empty_frames_and_replays(tmp_path):
    from eval_idlayer import load_cache

    class Detector:
        def __init__(self):
            self.frame = 0
            self.expected = []
        def detect(self, image, threshold):
            self.frame += 1
            rows = (np.empty((0, 6)) if self.frame == 7 else
                    np.array([[40.123456789, 40., 55., 55., .900000001, 3.],
                              [100., 40., 115., 55., .8123456789, 2.]]))
            self.expected.append(rows[:, :5].copy())
            return rows
        def metadata(self):
            return {'backend': 'test'}

    detector = Detector()
    dump, mot, replay = tmp_path/'dump.npz', tmp_path/'mot.txt', tmp_path/'replay.txt'
    run_pipeline(fixture_video(tmp_path), mot, detector=detector, dump_detections=dump)
    data = load_cache(dump)
    assert data['n_frames'] == 12
    for frame, expected in enumerate(detector.expected, 1):
        actual = np.column_stack((data['boxes'], data['scores']))[data['frame_index'] == frame]
        np.testing.assert_array_equal(actual, expected)
    replay_cache(dump, replay, TrackerConfig())
    assert replay.read_bytes() == mot.read_bytes()


def test_failed_pipeline_does_not_publish_detection_dump(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path, n=11)
    dump = tmp_path/'dump.npz'
    dump.write_bytes(b'previous cache')
    with pytest.raises(ValueError, match='longer'):
        run_pipeline(source, tmp_path/'mot.txt', cache=cache, dump_detections=dump)
    assert dump.read_bytes() == b'previous cache'
    assert not list(tmp_path.glob('*.partial'))


@pytest.mark.parametrize('mode', [None, 'off', 'on'])
def test_motion_bridge_cli_reaches_tracker(tmp_path, monkeypatch, mode):
    import run_pipeline as module
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    seen = []
    original = module.SkyTracker

    def capture(fps, width, height, cfg):
        seen.append(cfg.reentry_motion_bridge)
        return original(fps, width, height, cfg)

    monkeypatch.setattr(module, 'SkyTracker', capture)
    output = tmp_path / 'tracks.txt'
    argv = ['--source', str(source), '--cache', str(cache), '--out', str(output)]
    if mode is not None:
        argv += ['--motion-bridge', mode]
    main(argv)
    assert seen == [mode == 'on']
    baseline = tmp_path / 'baseline.txt'
    replay_cache(cache, baseline, TrackerConfig(reentry_motion_bridge=mode == 'on'))
    assert output.read_bytes() == baseline.read_bytes()


@pytest.mark.parametrize('velocity,support', [(None, None), ('off', 0), ('on', 0), ('off', .25), ('on', .25), ('on', .75)])
def test_combo_cli_reaches_tracker_and_matches_replay(tmp_path, monkeypatch, velocity, support):
    import run_pipeline as module
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    seen = []
    original = module.SkyTracker

    def capture(fps, width, height, cfg):
        seen.append((cfg.active_velocity_evidence, cfg.output_min_support_s))
        return original(fps, width, height, cfg)

    monkeypatch.setattr(module, 'SkyTracker', capture)
    output = tmp_path / 'combo.txt'
    argv = ['--source', str(source), '--cache', str(cache), '--out', str(output), '--motion-bridge', 'on']
    if velocity is not None:
        argv += ['--active-velocity-evidence', velocity]
    if support is not None:
        argv += ['--output-min-support-s', str(support)]
    main(argv)
    assert seen == [(velocity == 'on', support or 0)]
    baseline = tmp_path / 'replay.txt'
    replay_cache(cache, baseline, TrackerConfig(reentry_motion_bridge=True,
                 active_velocity_evidence=velocity == 'on', output_min_support_s=support or 0))
    assert output.read_bytes() == baseline.read_bytes()
    lines = output.read_text().splitlines()
    assert lines == sorted(lines, key=lambda line: tuple(map(int, line.split(',')[:2])))


@pytest.mark.parametrize('value', ['-1', 'nan', 'inf'])
def test_support_cli_rejects_invalid_duration(tmp_path, value):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    with pytest.raises(SystemExit):
        main(['--source', str(source), '--cache', str(cache), '--out', str(tmp_path/'bad.txt'),
              '--output-min-support-s', value])


def test_velocity_cli_rejects_invalid_mode(tmp_path):
    with pytest.raises(SystemExit):
        main(['--source', 'unused', '--cache', 'unused', '--out', str(tmp_path/'bad.txt'),
              '--active-velocity-evidence', 'invalid'])


def _late_drone_cache(tmp_path, n=12, first=4):
    """One drone visible from frame `first`; earlier frames have no detections."""
    path = tmp_path / 'late_cache.npz'
    frames = np.arange(first, n + 1)
    boxes = np.array([[40. + 2 * i, 40., 55. + 2 * i, 55.] for i in range(len(frames))])
    np.savez(path, frames=np.arange(1, n+1), n_frames=np.array(n), boxes=boxes, scores=np.ones(len(frames))*.9,
             frame_index=frames, T=np.tile(np.eye(3)[:2], (n,1,1)), blind=np.zeros(n,bool),
             width=np.array(160), height=np.array(120), fps=np.array(20.), stab_ms=np.zeros(n))
    return path


@pytest.mark.parametrize('support_s', [0.0, 0.2])
def test_detection_txt_matches_organiser_format(tmp_path, support_s):
    source, cache = fixture_video(tmp_path), _late_drone_cache(tmp_path)
    output, submission = tmp_path/'tracks.txt', tmp_path/'detection.txt'
    summary = run_pipeline(source, output, cache=cache, detection_txt=submission, output_min_support_s=support_s)
    lines = submission.read_text().splitlines()
    rows = [line.split(',') for line in lines]
    assert all(len(r) == 8 for r in rows)
    assert not any(' ' in line for line in lines)
    # Frames start at 1, none skipped or out of order, every frame at least once.
    frames = [int(r[0]) for r in rows]
    assert frames == sorted(frames) and sorted(set(frames)) == list(range(1, 13))
    # The first six columns are exactly the six-column MOT rows; the rest are empty frames.
    tracked = [','.join(r[:6]) for r in rows if r[1] != '-1']
    assert tracked == output.read_text().splitlines()
    empty = [r for r in rows if r[1] == '-1']
    assert all(r[2:6] == ['0', '0', '0', '0'] for r in empty)
    assert {int(r[0]) for r in empty} == set(range(1, 13)) - {int(r[0]) for r in rows if r[1] != '-1'}
    assert 1 in {int(r[0]) for r in empty}
    # Unix seconds with decimals; answer never before got; same times for one frame.
    for r in rows:
        got, answer = float(r[6]), float(r[7])
        assert 1.7e9 < got <= answer < got + 60
        assert len(r[6].split('.')[1]) >= 3 and len(r[7].split('.')[1]) >= 3
    by_frame = {}
    for r in rows:
        assert by_frame.setdefault(r[0], (r[6], r[7])) == (r[6], r[7])
    info = summary['detection_txt']
    assert info['frames'] == 12 and info['empty_frames'] == len(empty)
    if support_s:
        # Rows held back for output support are answered when released, not earlier.
        assert info['delayed_frames'] > 0
        assert info['answer_latency_ms']['max'] >= info['answer_latency_ms']['p50']


def test_cli_detection_txt_auto_lands_next_to_video(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    main(['--source', str(source), '--cache', str(cache), '--out', str(tmp_path/'out'/'tracks.txt'),
          '--detection-txt', 'auto'])
    lines = (tmp_path/'detection.txt').read_text().splitlines()
    assert len({line.split(',')[0] for line in lines}) == 12


def test_detection_txt_cannot_overwrite_the_video(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    with pytest.raises(ValueError, match='separate path'):
        run_pipeline(source, tmp_path/'tracks.txt', cache=cache, detection_txt=source)
