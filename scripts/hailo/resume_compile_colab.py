"""Resume HEF compile from existing quantized HAR on x86 Colab only."""
import getpass
import hashlib
import os
from pathlib import Path
import platform
import time
if platform.system()!='Linux' or platform.machine()!='x86_64':
    raise RuntimeError('Resume compiler only on x86 Linux')
os.environ.setdefault('USER',getpass.getuser())
from hailo_sdk_client import ClientRunner
base=Path('/content/drive/MyDrive/primesol/hailo_compile/runs')
har=base/'yolov8s_drone_576x1024_quantized.har'
if not har.is_file():raise FileNotFoundError(har)
print('Resuming quantized HAR',har.name,har.stat().st_size,'bytes',flush=True)
runner=ClientRunner(har=str(har))
start=time.monotonic();hef=runner.compile()
p=base/'yolov8s_drone_576x1024.hef';p.write_bytes(hef)
sha=hashlib.sha256(hef).hexdigest();(base/'hef.sha256').write_text(sha+'\n')
print('COMPILE COMPLETE',p.name,len(hef),'bytes','seconds',time.monotonic()-start,'SHA256',sha,flush=True)
