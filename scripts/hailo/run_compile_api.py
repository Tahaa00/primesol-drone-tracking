"""Run after user-authorized Colab authentication; mirrors only compiler folder."""
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import threading
import traceback
import google.auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

FOLDER = os.environ['PRIMESOL_COMPILE_FOLDER_ID']
BASE = Path('/content/drive/MyDrive/primesol/hailo_compile')
BASE.mkdir(parents=True, exist_ok=True)
DRIVER_SHA256 = '5bf0b6813657203b8c1b9078a096e83cb19ad64f468dcac16e28ae96094d8a86'
credentials, _ = google.auth.default()

def service():
    return build('drive','v3',credentials=credentials,cache_discovery=False)

def children(api, folder):
    files=[];token=None
    while True:
        response=api.files().list(q=f"'{folder}' in parents and trashed = false",fields='nextPageToken,files(id,name,size,md5Checksum,mimeType)',pageToken=token,pageSize=100).execute()
        files.extend(response.get('files',[]));token=response.get('nextPageToken')
        if not token:return files

def digest(path, algorithm):
    h=hashlib.new(algorithm)
    with path.open('rb') as source:
        while block:=source.read(8*1024*1024):h.update(block)
    return h.hexdigest()

api=service()
by_name={item['name']:item for item in children(api,FOLDER)}
expected=['compiler_bundle.zip','run_compile_colab.py']+[f'dfc334.part{i:02d}' for i in range(6)]
for name in expected:
    item=by_name[name];target=BASE/name
    if target.exists() and target.stat().st_size==int(item['size']) and digest(target,'md5')==item['md5Checksum']:
        print('Already verified:',name,flush=True);continue
    temporary=target.with_name(name+'.download')
    with temporary.open('wb') as output:
        downloader=MediaIoBaseDownload(output,api.files().get_media(fileId=item['id']),chunksize=16*1024*1024)
        done=False
        while not done:_,done=downloader.next_chunk()
    if temporary.stat().st_size != int(item['size']) or digest(temporary,'md5') != item['md5Checksum']:
        raise RuntimeError('Remote file checksum mismatch: '+name)
    temporary.replace(target);print('Downloaded and MD5 verified:',name,target.stat().st_size,flush=True)
if digest(BASE/'run_compile_colab.py','sha256')!=DRIVER_SHA256:
    raise RuntimeError('Compiler driver SHA256 mismatch')
print('Eight compiler files verified; selecting mounted Drive or API persistence.',flush=True)
if os.path.ismount('/content/drive'):
    print('Mounted Drive detected; using direct persistence without an API watcher.',flush=True)
    runpy.run_path(str(BASE/'run_compile_colab.py'),run_name='__main__')
else:
    existing=[item for item in children(api,FOLDER) if item['name']=='runs' and item['mimeType']=='application/vnd.google-apps.folder']
    runs_id=existing[0]['id'] if existing else api.files().create(body={'name':'runs','mimeType':'application/vnd.google-apps.folder','parents':[FOLDER]},fields='id').execute()['id']
    runs=BASE/'runs';runs.mkdir(exist_ok=True)
    snapshot=Path('/content/compiler-upload-snapshots');snapshot.mkdir(exist_ok=True)
    stop=threading.Event();previous={};uploaded={}

    def sync(final=False):
        remote=service();known={i['name']:i for i in children(remote,runs_id)}
        for path in sorted(runs.iterdir()):
            if not path.is_file() or not path.stat().st_size:continue
            state=(path.stat().st_size,path.stat().st_mtime_ns)
            stable=previous.get(path.name)==state;previous[path.name]=state
            if uploaded.get(path.name)==state or (not final and not stable and path.suffix!='.log'):continue
            copy=snapshot/path.name;shutil.copyfile(path,copy)
            media=MediaFileUpload(str(copy),resumable=True,chunksize=8*1024*1024)
            if path.name in known:
                remote.files().update(fileId=known[path.name]['id'],media_body=media,fields='id,size').execute()
            else:
                remote.files().create(body={'name':path.name,'parents':[runs_id]},media_body=media,fields='id,size').execute()
            uploaded[path.name]=state;print('Saved to Drive runs/:',path.name,copy.stat().st_size,flush=True)

    def watcher():
        while not stop.wait(20):
            try:sync()
            except Exception as exc:print('Output sync retry pending:',type(exc).__name__,flush=True)

    thread=threading.Thread(target=watcher,daemon=True);thread.start()
    try:
        runpy.run_path(str(BASE/'run_compile_colab.py'),run_name='__main__')
    except BaseException:
        (runs/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        stop.set();thread.join(timeout=60)
        sync(final=True)
        print('Final compiler artifacts persisted to Drive folder',runs_id,flush=True)
