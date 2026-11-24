"""DroneSynth startup hook: runs $DS_RUN_SCRIPT when set (headless renders via synthue/run.py).

-ExecutePythonScript is not used because UE 5.8 sends QUIT_EDITOR a few frames after such a
startup script, which aborts a Movie Render Queue job (seen 2026-11-24).
"""
import os
import runpy

_script = os.environ.get("DS_RUN_SCRIPT")
if _script and os.path.isfile(_script):
    runpy.run_path(_script, run_name="__ds_main__")
