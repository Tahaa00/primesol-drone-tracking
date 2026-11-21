"""One recipe format for stills AND videos: a CSV row (synth/presets/stills_baseline.csv) -> knobs -> pipelines.

    python -m synth.recipe --sheet synth/presets/stills_baseline.csv --rows base_forest --videos --out runs/synth/recipe/NAME         --assets DIR [--dry-run]

row_to_knobs(row) is the single place that says what a row means (environment, drone count, size or distance, flight
paths, hazards, clip length). Adapters turn the knobs into
  * generate_args(row)   -> synth.generate --set overrides + preset-only extras (2d video pipeline),
  * synth3d_set(row)     -> synth3d --set key=value list (3d video pipeline, synth3d/presets/demo3d.yaml keys),
  * synth.stills         -> uses row_to_knobs / map_hazards directly (still pictures).
So a still and a video made from one row and seed show the same conditions. Not every pipeline can do every knob; the
adapters list what they could not apply in "not_applied" (also written to recipe.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ENVIRONMENTS = ("forest", "city", "mountains", "sunset", "snow", "overcast")
PATHS = ("free", "behind_tree", "exit_return", "crossing")
COLUMNS = ("name", "environment", "drones", "size_px", "path", "hazards", "pictures", "seed")
VIDEO_DEFAULTS = dict(clips="4", seconds="12", fps="30", pipeline="2d")
PIPELINES = ("2d", "3d", "both")


@dataclass
class Row:
    name: str
    environment: str
    drones: int
    size_px: tuple | None          # (lo, hi) drone width in px, or None when a distance is given
    distance_m: tuple | None       # (lo, hi) drone distance in metres
    paths: tuple
    hazards: tuple
    pictures: int
    seed: int
    clips: int = 4                  # video columns (optional in the sheet)
    seconds: float = 12.0
    fps: int = 30
    pipeline: str = "2d"            # 2d | 3d | both

    @property
    def size_text(self):
        if self.size_px:
            return f"{self.size_px[0]:g}-{self.size_px[1]:g} px"
        return f"{self.distance_m[0]:g}-{self.distance_m[1]:g} m"


def _range(text: str, what: str) -> tuple:
    parts = [p for p in text.replace(" ", "").split("-") if p != ""]
    try:
        v = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"{what}: cannot read '{text}'") from None
    if len(v) == 1:
        v = [v[0], v[0]]
    if len(v) != 2 or not 0 < v[0] <= v[1]:
        raise ValueError(f"{what}: '{text}' must be a number or a range lo-hi with 0 < lo <= hi")
    return v[0], v[1]


def parse_size(text: str):
    """'40-80' (px) -> ((40, 80), None); '30-60m' / '45m' (distance in metres) -> (None, (30, 60))."""
    t = text.strip().lower().replace("px", "")
    if t.endswith("m"):
        return None, _range(t[:-1], "distance_m")
    return _range(t, "size_px"), None


def parse_list(text: str, sep_chars: str = ";+,") -> tuple:
    t = text.strip().lower()
    for s in sep_chars:
        t = t.replace(s, ";")
    return tuple(x.strip() for x in t.split(";") if x.strip() and x.strip() != "none")


def parse_row(rec: dict, line: int = 0) -> Row:
    where = f"row {line} ({rec.get('name', '?')})"
    miss = [k for k in COLUMNS if rec.get(k) is None or str(rec[k]).strip() == ""]
    if miss:
        raise ValueError(f"{where}: missing column value(s): {', '.join(miss)}")
    env = rec["environment"].strip().lower()
    if env == "mountain":
        env = "mountains"
    if env not in ENVIRONMENTS:
        raise ValueError(f"{where}: environment '{env}' must be one of {', '.join(ENVIRONMENTS)}")
    paths = parse_list(rec["path"], "+,;")
    bad = [p for p in paths if p not in PATHS]
    if bad or not paths:
        raise ValueError(f"{where}: path {bad or 'is empty'}; use {', '.join(PATHS)} (join with +)")
    hazards = parse_list(rec["hazards"], ";,")
    map_hazards(hazards)                                   # raises on an unknown hazard
    try:
        drones, pictures, seed = int(rec["drones"]), int(rec["pictures"]), int(rec["seed"])
    except ValueError:
        raise ValueError(f"{where}: drones, pictures and seed must be whole numbers") from None
    if drones < 1 or pictures < 1:
        raise ValueError(f"{where}: drones and pictures must be >= 1")
    sz, dist = parse_size(rec["size_px"])
    vid = {k: (str(rec.get(k) or "").strip() or d) for k, d in VIDEO_DEFAULTS.items()}
    pipeline = vid["pipeline"].lower()
    if pipeline not in PIPELINES:
        raise ValueError(f"{where}: pipeline '{pipeline}' must be one of {', '.join(PIPELINES)}")
    try:
        clips, seconds, fps = int(vid["clips"]), float(vid["seconds"]), int(vid["fps"])
    except ValueError:
        raise ValueError(f"{where}: clips, seconds and fps must be numbers") from None
    if clips < 1 or seconds <= 0 or fps < 1:
        raise ValueError(f"{where}: clips, seconds and fps must be positive")
    return Row(rec["name"].strip(), env, drones, sz, dist, paths, hazards, pictures, seed, clips, seconds, fps, pipeline)


def read_sheet(path, only: list[str] | None = None) -> list[Row]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        miss = [c for c in COLUMNS if c not in (rd.fieldnames or [])]
        if miss:
            raise ValueError(f"sheet lacks column(s): {', '.join(miss)}")
        rows = [parse_row({k: (v or "") for k, v in r.items() if k}, i + 2) for i, r in enumerate(rd)
                if any((v or "").strip() for v in r.values())]
    names = [r.name for r in rows]
    if len(set(names)) != len(names):
        raise ValueError("sheet: row names must be unique")
    if only:
        unknown = [n for n in only if n not in names]
        if unknown:
            raise ValueError(f"unknown row(s) {unknown}; sheet has {names}")
        rows = [r for r in rows if r.name in only]
    return rows


# ----------------------------------------------------------------------------- hazards
@dataclass
class Hazards:
    """What the hazard names switch on. Everything but `dusk_grade` and `noise` maps to an existing generator knob."""
    cond: dict = field(default_factory=dict)         # overrides of the sampled conditions c[...]
    distractors: dict = field(default_factory=dict)  # kind -> probability (synth/distractors.py spawn)
    weather: str | None = None                       # generate.weather_layer kind
    dusk: bool = False                               # NEW knob: colour grade + dark exposure (plane gets its strobe)
    veil: float = 0.0                                # NEW knob: share of a flat sky-coloured veil over the picture (haze)
    noise: float = 1.0                               # multiplier of camera_fx lam_shot / lam_read (high ISO)


HAZARD_NAMES = ("birds", "plane", "insects", "haze", "dusk", "rain", "shake", "motion_blur", "compression", "noise")
DUSK_VEIL = (150, 140, 175)          # BGR of the dusk haze veil (pink-lilac)
DUSK_GRADE = (1.0, 0.82, 0.62)       # BGR gain of the dusk grade (warm, dim)


def map_hazards(names) -> Hazards:
    hz = Hazards()
    for n in names:
        if n in ("", "none"):
            continue
        if n not in HAZARD_NAMES:
            raise ValueError(f"unknown hazard '{n}'; use {', '.join(HAZARD_NAMES)}")
        if n == "birds":
            hz.distractors["bird"] = 1.0                                        # distractors.Bird
        elif n == "plane":
            hz.distractors["aircraft"] = 1.0                                    # distractors.Aircraft
        elif n == "insects":
            hz.distractors["insect"] = 1.0                                      # distractors.Insect
        elif n == "haze":
            hz.cond.update(haze_beta=0.012, air_light=0.25)                     # generate.render_drone haze + glare
            hz.veil = 0.22                                                      # smooth veil (weather "fog" is blotchy)
        elif n == "dusk":
            hz.dusk = True
            hz.cond.update(brightness=0.62)
        elif n == "rain":
            hz.weather = "rain"                                                 # generate.weather_layer rain
        elif n == "shake":
            hz.cond.update(shake_px=16.0, pan_events_per_min=6.0, pan_px=160.0)  # generate.shake_track
        elif n == "motion_blur":
            hz.cond.update(motion_blur=0.4)                                     # exposure share of the frame time
        elif n == "compression":
            hz.cond.update(jpeg_quality=18)
        elif n == "noise":
            hz.noise = 14.0
    return hz




# ----------------------------------------------------------------------------- knobs and adapters
F_PX_1080 = 1663.0        # synth.generate.F_PX: focal length in px at 1920 wide (60 deg HFOV)
F_PX_720 = 1108.0         # synth3d at 1280 wide, 60 deg
MEAN_WINGSPAN_M = 0.45


def row_to_knobs(row: Row) -> dict:
    """The one meaning of a row. Pure data (json-able), independent of the pipeline."""
    hz = map_hazards(row.hazards)
    return dict(
        row=row.name, seed=row.seed, environment=row.environment, n_drones=row.drones,
        size_px=list(row.size_px) if row.size_px else None,
        distance_m=list(row.distance_m) if row.distance_m else None,
        paths=list(row.paths), hazards=list(row.hazards),
        seconds=row.seconds, fps=row.fps, clips=row.clips, pipeline=row.pipeline,
        cond=dict(hz.cond), distractors=dict(hz.distractors), weather=hz.weather, dusk=hz.dusk, veil=hz.veil,
        noise=hz.noise)


def size_range_px(knobs: dict, f_px: float) -> tuple:
    """Drone width range in px: as given, or from the distance range with a 0.45 m wingspan (px = f * wing / Z)."""
    if knobs["size_px"]:
        return tuple(knobs["size_px"])
    lo_z, hi_z = knobs["distance_m"]
    return f_px * MEAN_WINGSPAN_M / hi_z, f_px * MEAN_WINGSPAN_M / lo_z


def generate_args(row: Row) -> dict:
    """2d pipeline: {'set': --set overrides valid for synth.generate, 'preset': keys only a preset file can carry,
    'not_applied': knobs the 2d generator does not have}."""
    k = row_to_knobs(row)
    lo, hi = size_range_px(k, F_PX_1080)
    ov = dict(n_drones=[k["n_drones"]] * 2, size_px=[round(lo, 1), round(hi, 1)], seconds=[k["seconds"]] * 2,
              fps=k["fps"], photo_category=[k["environment"]], background="scene",
              pass_behind_prob=1.0 if "behind_tree" in k["paths"] else 0.0,
              exit_rate_per_min=[60, 60] if "exit_return" in k["paths"] else [0, 0],
              crossing_prob=1.0 if "crossing" in k["paths"] else 0.0)
    extras = dict(close_share=0.0)
    for key, v in k["cond"].items():
        if key == "air_light":
            extras[key] = [v, v]
        elif key == "jpeg_quality":
            ov[key] = [v, v + 8]
        else:
            ov[key] = [v, v]
    if k["distractors"]:
        ov["distractors"] = k["distractors"]
    if k["weather"]:
        ov["weather"] = k["weather"]
    n_a = []
    if k["dusk"]:
        n_a.append("dusk colour grade (only the exposure part: brightness)")
    if k["veil"]:
        n_a.append("haze veil (only haze_beta and air_light)")
    if k["noise"] != 1.0:
        n_a.append("noise (ISO) multiplier")
    if "crossing" in k["paths"]:
        n_a.append("crossing: no steered close crossing in the 2d clip generator; crossing_prob only")
    return dict(set=ov, preset=extras, not_applied=n_a)


def _flow(v) -> str:
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


def _flow3d(v) -> str:
    """synth3d reads a small YAML subset: unquoted keys and words, [a, b] and {k: v}."""
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_flow3d(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_flow3d(x) for x in v) + "]"
    return str(v)


def synth3d_set(row: Row) -> dict:
    """3d pipeline (synth3d/presets/demo3d.yaml keys): {'set': ['drone.n_drones=[2, 2]', ...], 'not_applied': [...]}."""
    k = row_to_knobs(row)
    dist = k["distance_m"] or [round(F_PX_720 * MEAN_WINGSPAN_M / k["size_px"][1], 1),
                               round(F_PX_720 * MEAN_WINGSPAN_M / k["size_px"][0], 1)]
    mode = {"free": 1}
    if "behind_tree" in k["paths"]:
        mode = {"pass_behind": 1}
    elif "exit_return" in k["paths"]:
        mode = {"exit_return": 1}
    sets = {"drone.n_drones": [k["n_drones"]] * 2, "drone.distance_m": [min(dist), max(dist)],
            "drone.path_mode": mode, "clip.seconds": k["seconds"], "clip.fps": k["fps"]}
    n_a = []
    sets["sky.hdri"] = ["belfast_sunset"] if (k["environment"] == "sunset" or k["dusk"]) else ["farmland_overcast"]
    if k["dusk"]:
        sets["sky.strength"] = [0.35, 0.5]
    if k["environment"] == "forest":
        sets["trees.count"] = [4, 6]
    elif k["environment"] in ("city", "mountains", "snow"):
        n_a.append(f"environment {k['environment']}: 3d has an HDRI sky and trees only")
    if "shake" in k["hazards"]:
        sets["camera.shake"] = [0.3, 0.6]
    for h in k["hazards"]:
        if h not in ("dusk", "shake"):
            n_a.append(f"hazard {h}: no 3d knob yet")
    if "crossing" in k["paths"]:
        n_a.append("crossing: no 3d knob")
    return dict(set=[f"{key}={_flow3d(v)}" for key, v in sets.items()], not_applied=n_a)


# ----------------------------------------------------------------------------- video commands
def video_plan(row: Row, out: Path, assets: str, python: str = sys.executable) -> list[dict]:
    """The commands (and their recipe records) for one row. Clip names start with the row name; the seed is the row's."""
    plans = []
    if row.pipeline in ("2d", "both"):
        g = generate_args(row)
        preset_file = out / row.name / "2d" / f"{row.name}.yaml"
        cmd = [python, "-m", "synth.generate", "--assets", assets, "--out", str(out / row.name / "2d"),
               "--preset", str(preset_file), "--clips", str(row.clips), "--seed", str(row.seed)]
        for key, v in g["set"].items():
            cmd += ["--set", f"{key}={_flow(v)}"]
        plans.append(dict(pipeline="2d", cmd=cmd, preset_file=str(preset_file), preset_extras=g["preset"],
                          set=g["set"], not_applied=g["not_applied"]))
    if row.pipeline in ("3d", "both"):
        g = synth3d_set(row)
        cmd = ["blender", "-b", "-P", "synth3d/make_scene.py", "--", "--out", str(out / row.name / "3d"),
               "--name", row.name, "--clips", str(row.clips), "--seed", str(row.seed)]
        for kv in g["set"]:
            cmd += ["--set", kv]
        plans.append(dict(pipeline="3d", cmd=cmd, set=g["set"], not_applied=g["not_applied"]))
    return plans


def write_recipe(out: Path, rows: list[Row], plans: dict, sheet: str):
    rec = dict(sheet=sheet, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               rows=[dict(name=r.name, seed=r.seed, knobs=row_to_knobs(r), runs=plans[r.name]) for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


def run_plan(plan: dict, base_preset: str = "demo") -> int:
    if plan["pipeline"] == "2d":
        import yaml
        from synth.generate import load_preset
        preset = load_preset(base_preset)
        preset.update(plan["preset_extras"])
        Path(plan["preset_file"]).parent.mkdir(parents=True, exist_ok=True)
        Path(plan["preset_file"]).write_text(yaml.safe_dump(preset), encoding="utf-8")
        return subprocess.call(plan["cmd"])
    if shutil.which(plan["cmd"][0]) is None:
        print("3d: blender not on PATH; run this yourself:\n  " + " ".join(plan["cmd"]))
        return 0
    return subprocess.call(plan["cmd"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sheet", required=True)
    p.add_argument("--rows", help="comma list of row names")
    p.add_argument("--videos", action="store_true", help="make the training clips (2d: synth.generate; 3d: blender)")
    p.add_argument("--out", required=True)
    p.add_argument("--assets", default=os.environ.get("SYNTH_ASSETS"))
    p.add_argument("--pipeline", choices=PIPELINES, help="override the sheet's pipeline column")
    p.add_argument("--clips", type=int, help="override the sheet's clips column")
    p.add_argument("--seconds", type=float, help="override the sheet's seconds column")
    p.add_argument("--dry-run", action="store_true", help="write recipe.json and print the commands, run nothing")
    a = p.parse_args(argv)
    try:
        rows = read_sheet(a.sheet, a.rows.split(",") if a.rows else None)
    except ValueError as e:
        sys.exit(f"sheet error: {e}")
    for r in rows:
        r.pipeline = a.pipeline or r.pipeline
        r.clips = a.clips or r.clips
        r.seconds = a.seconds or r.seconds
    if not a.videos:
        sys.exit("nothing to do: add --videos (stills: python -m synth.stills)")
    if not a.assets:
        sys.exit("--assets (or env SYNTH_ASSETS) is required")
    out = Path(a.out)
    plans = {r.name: video_plan(r, out, a.assets) for r in rows}
    write_recipe(out, rows, plans, Path(a.sheet).name)
    for r in rows:
        for pl in plans[r.name]:
            print(f"[{r.name} {pl['pipeline']}] " + " ".join(pl["cmd"]))
            for n in pl["not_applied"]:
                print(f"    not applied: {n}")
    if a.dry_run:
        return 0
    rc = 0
    for r in rows:
        for pl in plans[r.name]:
            rc |= run_plan(pl) != 0
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
