"""The actual calibration array length must reach DFC's calibration config."""
import importlib.util
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pytest


@pytest.mark.parametrize('requested,expected', [(500, 3), (2, 2)])
def test_calibration_count_forwarded_to_sdk(tmp_path, monkeypatch, requested, expected):
    path = Path(__file__).resolve().parents[1] / 'scripts/hailo/compile_hef.py'
    spec = importlib.util.spec_from_file_location('hailo_compile_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    observed = {}

    class Runner:
        def __init__(self, **kwargs): pass
        def translate_onnx_model(self, *args, **kwargs): pass
        def save_har(self, path): Path(path).write_bytes(b'checkpoint')
        def get_hn_dict(self):
            layers = {}
            for stride in (8, 16, 32):
                for kind, channels in [('reg', 64), ('cls', 1)]:
                    name = f'{kind}{stride}'
                    shape = [-1, 32 // stride, 32 // stride, channels]
                    layers[name] = {'output_shapes': [shape]}
                    layers['out_' + name] = {'type': 'output_layer', 'input': [name], 'output_shapes': [shape]}
            return {'layers': layers}
        def load_model_script(self, value): observed['script'] = value
        def optimize(self, data): observed['count'] = len(data)
        def compile(self): return b'hef'

    monkeypatch.setitem(sys.modules, 'hailo_sdk_client', types.SimpleNamespace(ClientRunner=Runner))
    images = tmp_path / 'images'
    images.mkdir()
    for i in range(3):
        assert cv2.imwrite(str(images / f'{i}.jpg'), np.full((8, 8, 3), i, np.uint8))
    onnx = tmp_path / 'existing.onnx'
    onnx.write_bytes(b'existing-export')
    monkeypatch.setattr(sys, 'argv', ['compile_hef.py', '--onnx', str(onnx), '--calib-dir', str(images),
                                     '--out-dir', str(tmp_path / 'out'), '--height', '32', '--width', '32',
                                     '--calib-size', str(requested), '--opt-level', '0', '--fast-compile'])
    module.main()
    assert observed['count'] == expected
    assert f'model_optimization_config(calibration, batch_size=1, calibset_size={expected})' in observed['script']


def test_probability_range_targets_resolved_class_heads_only():
    """Renamed rectangular heads retain probabilities without clipping DFL logits."""
    path = Path(__file__).resolve().parents[1] / 'scripts/hailo/compile_hef.py'
    spec = importlib.util.spec_from_file_location('hailo_compile_ranges', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = types.SimpleNamespace(height=576, width=1024, score_thr=.05,
                                 iou_thr=.6, max_det=50, opt_level=0,
                                 compression=0, fast_compile=True)
    heads = {}
    for stride in (8, 16, 32):
        for prefix, channels in [('boxes', 64), ('probability', 1)]:
            heads[f'custom/{prefix}{stride}'] = (1, 576 // stride, 1024 // stride, channels)
    config = module.make_nms_config(heads, args)
    script = module.make_model_script(config, Path('/tmp/nms.json'), args, calib_count=500)
    command = 'quantization_param([probability8, probability16, probability32], force_range_out=[0.0, 1.0])'
    assert script.count(command) == 1
    for stride in (8, 16, 32):
        assert script.index(f'change_output_activation(probability{stride}, sigmoid)') < script.index(command)
    assert script.index(command) < script.index('nms_postprocess(')
    assert 'quantization_param([boxes' not in script
    assert config['classes'] == 1 and config['image_dims'] == [576, 1024]
    assert 'normalization([0.0,0.0,0.0],[255.0,255.0,255.0],input_layer1)' in script
    assert 'optimization_level=0' in script
