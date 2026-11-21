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


def test_cached_pipeline_matches_existing_tracker_and_records_video(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path)
    output, baseline, demo = tmp_path/'tracks.txt', tmp_path/'baseline.txt', tmp_path/'demo.mp4'
    summary = run_pipeline(source, output, cache=cache, demo=demo)
    replay_cache(cache, baseline, TrackerConfig())
    assert output.read_bytes() == baseline.read_bytes()
    assert summary['rows'] > 0
    assert summary['cloud_enabled'] is False
    assert summary['cnn_enabled'] is False
    assert summary['mode'] == 'cached replay'
    assert all(len(line.split(',')) == 6 for line in output.read_text().splitlines())
    cap = cv2.VideoCapture(str(demo))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == summary['frames'] == 12


def test_bad_cache_cannot_replace_previous_output(tmp_path):
    source, cache = fixture_video(tmp_path), fixture_cache(tmp_path, n=11)
    output = tmp_path/'tracks.txt'
    output.write_text('keep previous evidence\n')
    with pytest.raises(ValueError, match='longer'):
        run_pipeline(source, output, cache=cache)
    assert output.read_text() == 'keep previous evidence\n'
    assert not list(tmp_path.glob('*.partial'))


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
