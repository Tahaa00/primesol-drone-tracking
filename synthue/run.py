"""DroneSynth end to end: shot YAML -> plan.json -> Unreal render -> clip folder.

    python -m synthue.run synth3d/shots/crossing.yaml --out out/ue --frames 60 --res 1280x720

Steps: synthue.plan builds plan.json; Unreal Editor (UE 5.8, project synthue/DroneSynth) runs
ue_scripts/build_render.py headless (started by Content/Python/init_unreal.py) and writes MRQ passes plus done.json; this script splits the
multilayer EXRs into render/rgb (PNG) and render/objectid; synthue.post.finish_clip writes the clip.

The editor often crashes on quit after the render; success is judged from done.json and the
frames on disk, never from the exit code. Editor path: --editor, $DS_UE_EDITOR, or the first
`Epic Games/*/Engine/Binaries/Win64/UnrealEditor.exe` under Program Files.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPROJECT = HERE / "DroneSynth" / "DroneSynth.uproject"
SCRIPT = HERE / "ue_scripts" / "build_render.py"
ID_HINTS = ("objectid", "hitproxy", "cryptomatte")


def find_editor(explicit=None):
    for cand in (explicit, os.environ.get("DS_UE_EDITOR")):
        if cand and Path(cand).is_file():
            return Path(cand)
    root = os.environ.get("ProgramFiles", r"C:\Program Files")
    hits = sorted(glob.glob(os.path.join(root, "Epic Games", "*", "Engine", "Binaries", "Win64", "UnrealEditor.exe")))
    if not hits:
        raise FileNotFoundError("UnrealEditor.exe not found; pass --editor or set DS_UE_EDITOR")
    return Path(hits[-1])


def linear_to_srgb8(x):
    """Linear [0,1] float -> sRGB uint8 (matches the MRQ PNG of the same frame, MAE 0.001)."""
    import numpy as np
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (s * 255.0 + 0.5).astype(np.uint8)


def sort_passes(render_dir):
    """Split MRQ multilayer EXRs (render_dir/NNNN.exr) into rgb/NNNN.png and objectid/NNNN.exr."""
    import OpenEXR
    from PIL import Image

    render_dir = Path(render_dir)
    rgb, oid = render_dir / "rgb", render_dir / "objectid"
    rgb.mkdir(exist_ok=True)
    oid.mkdir(exist_ok=True)
    for exr in sorted(render_dir.glob("*.exr")):
        with OpenEXR.File(str(exr)) as f:
            pixels = f.channels()["RGBA"].pixels
        Image.fromarray(linear_to_srgb8(pixels[..., :3])).save(rgb / f"{exr.stem}.png")
        shutil.move(str(exr), oid / exr.name)
    return len(list(rgb.glob("*.png"))), len(list(oid.glob("*.exr")))


def render(plan_path, render_dir, editor, timeout_s=3600, log_path=None):
    """Run the editor once; return the parsed done.json."""
    render_dir = Path(render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    done = render_dir / "done.json"
    done.unlink(missing_ok=True)
    env = dict(os.environ, DS_PLAN=str(Path(plan_path).resolve()), DS_RENDER=str(render_dir.resolve()).replace("\\", "/"),
               DS_DONE=str(done.resolve()), DS_RUN_SCRIPT=str(SCRIPT))
    # Content/Python/init_unreal.py runs DS_RUN_SCRIPT; -ExecutePythonScript would quit mid-render.
    cmd = [str(editor), str(UPROJECT), "-unattended", "-nosplash", "-nop4", "-stdout"]
    log_path = Path(log_path or render_dir / "ue.log")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        try:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            pass
    if not done.is_file():
        raise RuntimeError(f"Unreal wrote no done.json after {time.time() - t0:.0f} s; see {log_path}")
    result = json.loads(done.read_text(encoding="utf-8"))
    result["seconds"] = round(time.time() - t0, 1)
    if not result.get("success"):
        raise RuntimeError(f"Unreal render failed: {result.get('error', 'MRQ reported failure')}; see {log_path}")
    return result


def run(shot, out, frames=None, res=None, editor=None, name=None, timeout_s=3600):
    from synthue.plan import make_plan
    from synthue.post import finish_clip

    out = Path(out)
    name = name or Path(shot).stem
    work = out / "ue" / name
    plan = make_plan(shot, work, frames=frames, res=res)
    info = render(work / "plan.json", work / "render", find_editor(editor), timeout_s=timeout_s)
    n_rgb, n_id = sort_passes(work / "render")
    if n_rgb == 0:
        raise RuntimeError(f"No PNG frames in {work / 'render'}")
    result = finish_clip(work / "render", plan, out / "clips" / name)
    result.update(render_seconds=info["seconds"], rgb_frames=n_rgb, id_frames=n_id)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shot", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int)
    p.add_argument("--res", help="WxH, e.g. 1280x720")
    p.add_argument("--name")
    p.add_argument("--editor")
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args(argv)
    try:
        r = run(a.shot, a.out, a.frames, a.res, a.editor, a.name, a.timeout)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in r.items() if isinstance(v, (int, float, str))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
