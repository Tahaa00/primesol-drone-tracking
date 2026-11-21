"""Calibrate all 500 train images and compile a separate artifact on x86 Colab."""
import getpass
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
from types import SimpleNamespace
import time

if platform.system() != 'Linux' or platform.machine() != 'x86_64':
    raise RuntimeError('Run this script only on x86 Linux Colab')
os.environ.setdefault('USER', getpass.getuser())
os.environ['CUDA_VISIBLE_DEVICES'] = ''
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
from hailo_sdk_client import ClientRunner
base = Path('/content/drive/MyDrive/primesol/hailo_compile')
source = Path(os.environ.get('PRIMESOL_COMPILER_SOURCE', str(base / 'compile_hef.py')))
expected_source_sha = 'c348fe145812a2766fab323c294aa43b8acc555b39a51c292d5d87fd685c6baa'
if hashlib.sha256(source.read_bytes()).hexdigest() != expected_source_sha:
    raise RuntimeError('Fixed compiler source SHA256 mismatch')
spec = importlib.util.spec_from_file_location('compile_hef_fixed', source)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
runs = base / 'runs'
stem = runs / 'yolov8s_drone_576x1024_cal500'
original = runs / 'yolov8s_drone_576x1024.hef'
original_sha = hashlib.sha256(original.read_bytes()).hexdigest()
expected_original_sha = '916108405558d7438a8e6015f11cd2f3f18bfc9f598703a6a94f96dd9005cd5f'
if original_sha != expected_original_sha:
    raise RuntimeError('Validated 64-entry HEF changed; preserve it before continuing')
args = SimpleNamespace(height=576, width=1024, score_thr=.05, iou_thr=.6, max_det=50,
                       opt_level=0, compression=0, fast_compile=True, calib_size=500)
quantized = Path(str(stem) + '_quantized.har')
alls = Path(str(stem) + '.alls')
command = 'model_optimization_config(calibration, batch_size=1, calibset_size=500)'
if quantized.exists():
    if not alls.exists() or command not in alls.read_text():
        raise RuntimeError('Existing cal500 checkpoint lacks explicit 500-entry calibration config')
    print('Resuming existing cal500 quantized HAR, preserving prior optimization.', flush=True)
    runner = ClientRunner(har=str(quantized))
else:
    runner = ClientRunner(har=str(runs / 'yolov8s_drone_576x1024_parsed.har'))
    data = helper.calibration_array(Path('/content/primesol_hailo_compile/calibration/images/train'),
                                    500, 576, 1024)
    if len(data) != 500:
        raise RuntimeError('Expected exactly 500 existing train-only calibration images')
    config = helper.make_nms_config(helper.output_heads(runner.get_hn_dict()), args)
    config_path = Path(str(stem) + '_nms.json')
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    script = helper.make_model_script(config, config_path, args, calib_count=len(data))
    if command not in script:
        raise RuntimeError('Actual calibration count was not forwarded to SDK')
    alls.write_text(script)
    print('Explicit cal500 ALLS:\n' + script, flush=True)
    runner.load_model_script(script)
    start = time.monotonic()
    runner.optimize(data)
    print('CAL500 QUANTIZATION COMPLETE seconds', time.monotonic()-start, flush=True)
    del data
    runner.save_har(str(quantized))
start = time.monotonic()
hef = runner.compile()
artifact = Path(str(stem) + '.hef')
artifact.write_bytes(hef)
sha = hashlib.sha256(hef).hexdigest()
Path(str(stem) + '.sha256').write_text(sha + '\n')
if hashlib.sha256(original.read_bytes()).hexdigest() != original_sha:
    raise RuntimeError('Validated original HEF changed during cal500 run')
print('CAL500 COMPILE COMPLETE', artifact.name, len(hef), 'bytes seconds',time.monotonic()-start,
      'SHA256',sha,'original64_preserved',original_sha,flush=True)
