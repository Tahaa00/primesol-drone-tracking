"""Run in a dedicated Colab CPU runtime after mounting Drive, never on Mac/Pi."""
import hashlib
import getpass
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile

if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
    raise RuntimeError('Compiler requires x86 Linux; do not run this driver on Mac or Pi')
BASE = Path('/content/drive/MyDrive/primesol/hailo_compile')
if not BASE.is_dir():
    raise RuntimeError('Mount Google Drive; expected MyDrive/primesol/hailo_compile')
BASE.joinpath('runs').mkdir(exist_ok=True)
LOG = BASE / 'runs' / 'bootstrap.log'

def run(args):
    print('RUN:', ' '.join(map(str,args)), flush=True)
    with LOG.open('a', buffering=1) as log:
        process = subprocess.Popen(list(map(str,args)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        if process.wait():
            raise RuntimeError(f'Command failed with exit {process.returncode}; see {LOG}')

work = Path('/content/primesol_hailo_compile')
work.mkdir(exist_ok=True)
with zipfile.ZipFile(BASE/'compiler_bundle.zip') as z:
    z.extractall(work)
wheel = Path('/content/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl')
parts = sorted(BASE.glob('dfc334.part*'))
if len(parts) != 6 or [p.name for p in parts] != [f'dfc334.part{i:02d}' for i in range(6)]:
    raise RuntimeError('Expected six wheel chunks dfc334.part00 through dfc334.part05')
with wheel.open('wb') as out:
    for part in parts:
        with part.open('rb') as inp:
            shutil.copyfileobj(inp,out,8*1024*1024)

expected = (work/'wheel.sha256').read_text().strip()
if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
    raise RuntimeError('DFC wheel checksum mismatch')
run([sys.executable,'-m','pip','install','-q','uv'])
uv = shutil.which('uv')
run([uv,'venv','--python','3.10','/content/dfc-venv','--allow-existing'])
python = Path('/content/dfc-venv/bin/python')
# NumPy pin comes from DFC; keep OpenCV on a compatible 1.x wheel.
run([uv,'pip','install','--python',python,wheel,'opencv-python==4.11.0.86'])
run([python,'-c','import platform, importlib.metadata as m; print(platform.platform()); print("DFC",m.version("hailo-dataflow-compiler")); import hailo_sdk_client; print("DFC import OK")'])
calib = work/'calibration'
calib.mkdir(exist_ok=True)
with tarfile.open(work/'calib500.tar') as archive:
    archive.extractall(calib, filter='data')
images = sorted(calib.rglob('*.jpg'))
if len(images) != 500 or any('train' not in p.parts for p in images):
    raise RuntimeError('Calibration must contain exactly 500 train-split JPG images')
print('Calibration train JPEG count:', len(images), flush=True)
# No new training. CPU optimization level zero is a deployment trial, not final accuracy evidence.
os.environ.setdefault('USER',getpass.getuser())
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['PYTHONUNBUFFERED']='1'
run([python,work/'scripts/hailo/compile_hef.py','--onnx',work/'best_576x1024.onnx',
     '--calib-dir',calib/'images/train','--out-dir',BASE/'runs','--height','576','--width','1024',
     '--opt-level','0','--fast-compile','--calib-size','500'])
hef = BASE/'runs/yolov8s_drone_576x1024.hef'
if not hef.is_file() or not hef.stat().st_size:
    raise RuntimeError('Compilation returned without a nonempty HEF')
checksum = hashlib.sha256(hef.read_bytes()).hexdigest()
BASE.joinpath('runs/hef.sha256').write_text(checksum+'\n')
print('COMPILE COMPLETE', hef.name, hef.stat().st_size, 'bytes SHA256',checksum, flush=True)
print('Next: parse and benchmark on existing Pi HailoRT4.23 before considering any runtime change.',flush=True)
