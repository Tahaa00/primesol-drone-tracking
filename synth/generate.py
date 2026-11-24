"""2D copy-paste generator of synthetic drone videos with MOT + YOLO ground truth.

    python -m synth.generate --assets ASSET_DIR --out OUT_DIR --preset fara_like --clips 20 --workers 8 --seed 1
    python -m synth.generate --assets ASSET_DIR --out OUT_DIR --preset stress --clips 1 --preview   # OpenCV window

Assets come from `synth/prepare_assets.py` (real cut-outs + real background clips with the drones painted out).
Each clip: OUT/clips/<name>/clip.mp4, gt.txt (frame,id,left,top,width,height,1,1,1; frames from 1),
conditions.json (the knob values), preview/*.jpg (10 overlay frames). YOLO dataset: OUT/yolo/{images,labels}, data.yaml.

Model: every drone lives in a virtual 3D box in front of the camera (X right, Y down, Z distance in metres) with a
max speed / acceleration, hover jitter and bank tilt; pinhole projection px = f * size_m / Z (f from a 60 deg HFOV).
The real background clip's camera motion is applied to the drones so they move with the handheld scene.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

from synth.depth import Z_NEAR, rel_to_metres

W, H = 1920, 1080
HFOV_DEG = 60.0
F_PX = (W / 2) / math.tan(math.radians(HFOV_DEG / 2))  # ~1663 px
CX, CY = W / 2, H / 2
PRESET_DIR = Path(__file__).parent / "presets"
HORIZON_FILE = Path(__file__).parent / "photo_horizons.yaml"
MIN_HORIZON = 0.15          # photos with less sky than this are never used


def load_horizons() -> dict:
    """Hand-curated horizon (sky fraction of the 16:9 cover-crop height) per photo stem."""
    try:
        return {str(k): float(v) for k, v in (yaml.safe_load(open(HORIZON_FILE)) or {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


# ---------------------------------------------------------------- knobs
def load_preset(name: str) -> dict:
    p = Path(name)
    if not p.exists():
        p = PRESET_DIR / f"{name}.yaml"
    return yaml.safe_load(open(p))


def _pick(rng: np.random.Generator, v, integer=False, log=False):
    """Range [a, b] -> uniform sample; dict -> weighted choice; scalar -> as is."""
    if isinstance(v, dict):
        keys = list(v)
        w = np.array([v[k] for k in keys], float)
        return keys[int(rng.choice(len(keys), p=w / w.sum()))]
    if isinstance(v, (list, tuple)) and len(v) == 2:
        a, b = v
        if integer:
            return int(rng.integers(int(a), int(b) + 1))
        if log and a > 0:
            return float(math.exp(rng.uniform(math.log(a), math.log(b))))
        return float(rng.uniform(a, b))
    return v


INT_KNOBS = {"n_drones", "birds", "jpeg_quality"}
RANGE_KNOBS = {"seconds", "n_drones", "size_px", "speed_mps", "exit_rate_per_min", "brightness", "motion_blur",
               "shake_px", "jpeg_quality", "haze_beta", "camouflage", "birds", "drift_px", "roll_deg",
               "pan_events_per_min", "pan_px", "depth_change", "camera_move", "exit_seconds"}
CHOICE_KNOBS = {"background", "weather"}          # str or {name: weight}
BOOL_KNOBS = {"crossing", "occlusion", "lookalike"}
OTHER_KNOBS = {"fps", "tone", "light_share", "photo_category", "soft_share", "crossing_prob", "pass_behind_prob",
               "distractors", "pass_behind_clip_share", "pass_behind_photos"}
BG_KINDS = ("video", "still", "photo", "scene")   # scene = photo + metric scene model (synth/compose_scene.py)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_override(k: str, v):
    """Return the cleaned value of a --set override or raise ValueError with a readable message."""
    if k in RANGE_KNOBS:
        if _is_num(v):
            val = v
        elif isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v):
            val = sorted(v)
        else:
            raise ValueError(f"'{k}' needs a number (n_drones=3) or a range [lo, hi] (n_drones=[2,3]), got {v!r}")
        lo = val if _is_num(val) else val[0]
        if k in INT_KNOBS and lo < 0:
            raise ValueError(f"'{k}' must be >= 0, got {v!r}")
        if k == "n_drones" and (val if _is_num(val) else val[1]) < 1:
            raise ValueError("'n_drones' must be at least 1")
        return val
    if k in CHOICE_KNOBS:
        if isinstance(v, str) or (isinstance(v, dict) and v and all(_is_num(x) and x >= 0 for x in v.values())):
            names = [v] if isinstance(v, str) else list(v)
            if k == "background" and any(x not in BG_KINDS for x in names):
                raise ValueError(f"'background' must be one of {BG_KINDS} or {{video: 0.5, photo: 0.5}}, got {v!r}")
            return v
        raise ValueError(f"'{k}' needs a name or a weight map like {{none: 1.0}}, got {v!r}")
    if k in BOOL_KNOBS:
        if isinstance(v, bool):
            return v
        raise ValueError(f"'{k}' needs true/false, got {v!r}")
    if k == "photo_category":
        if isinstance(v, str):
            return [v]
        if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
            return list(v)
        raise ValueError(f"'photo_category' needs a name or a list of names (forest, city, ...), got {v!r}")
    if k in OTHER_KNOBS:
        return v
    valid = sorted(RANGE_KNOBS | CHOICE_KNOBS | BOOL_KNOBS | {"photo_category"})
    raise ValueError(f"unknown knob '{k}'. Valid knobs: {', '.join(valid)}")


def parse_overrides(items: list[str]) -> dict:
    """['n_drones=3', 'n_drones=[2,3]'] -> {knob: value}; scalar, [lo, hi] or YAML value. Raises ValueError."""
    out = {}
    for kv in items:
        if "=" not in kv:
            raise ValueError(f"--set expects knob=value, got '{kv}'")
        k, v = kv.split("=", 1)
        k = k.strip()
        try:
            val = yaml.safe_load(v)
        except yaml.YAMLError as e:
            raise ValueError(f"cannot read value of '{k}': {v!r} ({e})") from None
        out[k] = validate_override(k, val)
    return out


def sample_conditions(preset: dict, rng: np.random.Generator, overrides: dict | None = None) -> dict:
    c = dict(
        seconds=_pick(rng, preset["seconds"]), fps=int(preset.get("fps", 30)),
        n_drones=_pick(rng, preset["n_drones"], integer=True),
        light_share=float(preset["tone"].get("light", 0.0)) / max(sum(preset["tone"].values()), 1e-9),
        size_px=_pick(rng, preset["size_px"], log=True), size_px_range=list(preset["size_px"]),
        speed_mps=_pick(rng, preset["speed_mps"]),
        exit_rate_per_min=_pick(rng, preset["exit_rate_per_min"]),
        exit_seconds_max=float(preset["exit_seconds"][1]), exit_seconds_min=float(preset["exit_seconds"][0]),
        crossing=bool(rng.random() < preset.get("crossing_prob", 0.0)),
        brightness=_pick(rng, preset["brightness"]),
        background=_pick(rng, preset["background"]),
        motion_blur=_pick(rng, preset["motion_blur"]),
        shake_px=_pick(rng, preset["shake_px"]),
        jpeg_quality=int(_pick(rng, preset["jpeg_quality"])),
        haze_beta=_pick(rng, preset["haze_beta"]),
        occlusion=bool(rng.random() < preset.get("occlusion", 0.0)),
        camouflage=_pick(rng, preset["camouflage"]),
        weather=_pick(rng, preset["weather"]),
        lookalike=bool(rng.random() < preset.get("lookalike", 0.0)),
        birds=_pick(rng, preset["birds"], integer=True),
    )
    # newer knobs; a missing knob keeps the old behaviour (0 = off, depth_change None = legacy random-z goals)
    c["drift_px"] = _pick(rng, preset.get("drift_px", 0.0))
    c["roll_deg"] = _pick(rng, preset.get("roll_deg", 0.0))
    c["pan_events_per_min"] = _pick(rng, preset.get("pan_events_per_min", 0.0))
    c["pan_px"] = _pick(rng, preset.get("pan_px", 0.0))
    c["camera_move"] = _pick(rng, preset.get("camera_move", 60.0))
    c["depth_change"] = _pick(rng, preset["depth_change"]) if "depth_change" in preset else None
    c["air_light"] = _pick(rng, preset.get("air_light", 0.0))
    c["crop_sources"] = list(preset.get("crop_sources") or [])
    c["crop_min_sharpness"] = float(preset.get("crop_min_sharpness", 0.0) or 0.0)
    c["distractors"] = dict(preset.get("distractors") or {})     # scene mode: {bird: p, aircraft: p, ...} per clip
    cat = preset.get("photo_category")
    c["photo_category"] = [cat] if isinstance(cat, str) else (list(cat) if cat else [])
    c["seconds"] = round(c["seconds"], 1)
    for k, v in (overrides or {}).items():
        v = validate_override(k, v)
        if k in RANGE_KNOBS - {"exit_seconds"} or k in CHOICE_KNOBS:
            c[k] = _pick(rng, v, integer=k in INT_KNOBS, log=(k == "size_px"))
            if k == "size_px" and isinstance(v, list):
                c["size_px_range"] = list(v)
        elif k == "exit_seconds":
            lo, hi = (v, v) if _is_num(v) else v
            c["exit_seconds_min"], c["exit_seconds_max"] = float(lo), float(hi)
        else:
            c[k] = v
    c["seconds"] = round(float(c["seconds"]), 1)
    # pass_behind_prob: chance PER DRONE that it is scripted to fly behind a tree/building (photo backgrounds only)
    pb = float(c.get("pass_behind_prob", preset.get("pass_behind_prob", 0.0)) or 0.0)
    c["pass_behind_prob"] = pb
    c["pass_behind_drones"] = [bool(rng.random() < pb) for _ in range(int(c["n_drones"]))] if pb > 0 else [False] * int(c["n_drones"])
    return c


# ---------------------------------------------------------------- assets
# matte quality limits, picked from the 216 sharp dark practice cut-outs (p50 / p95: cc 1.00 / p5 0.98, pale 0.25 / 0.44,
# perim 6.3 / 9.0, green -2 / 2): beyond them the cut-out is a speckled, pale-patched, green-rimmed or box-shaped paste.
# Only cut-outs at least MATTE_MIN_W px wide are judged: smaller ones are pixel noise for these signals.
MATTE_LIMITS = dict(cc_min=0.985, specks_max=8, perim_max=9.5, pale_max=0.36, green_max=12.0, rect_max=0.80)
MATTE_MIN_W = 40


def matte_quality(crop: np.ndarray, bg_ref) -> dict:
    """Signals of a bad cut-out (BGRA crop): cc = share of the opaque matte in its largest connected part, specks =
    number of other parts, perim = outline length / sqrt(area) (ragged speckle mattes), pale = share of the opaque
    core that is as bright as the old background, green = green excess of the matte (p90, green-screen style rim),
    rect = share of the matte's bounding box that is opaque (a filled rectangle is not a drone)."""
    a = crop[..., 3].astype(np.float32) / 255.0
    op = (a > 0.5).astype(np.uint8)
    area = float(op.sum())
    if area < 4:
        return dict(cc=0.0, specks=99, perim=99.0, pale=1.0, green=0.0, rect=1.0)
    n, _, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    cs, _ = cv2.findContours(op, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    _, _, bw, bh = cv2.boundingRect(op)
    rgb = crop[..., :3].astype(np.float32)
    wl = np.array([0.114, 0.587, 0.299], np.float32)
    core = a > 0.9
    pale = float(((rgb @ wl)[core] > 0.75 * float(np.array(bg_ref, np.float32) @ wl)).mean()) if core.any() else 1.0
    g = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
    return dict(cc=float(st[1:, cv2.CC_STAT_AREA].max() / area), specks=int(n - 2),
                perim=float(sum(len(c) for c in cs) / math.sqrt(area)), pale=pale,
                green=float(np.percentile(g[a > 0.3], 90)), rect=float(area / (bw * bh)))


def matte_ok(q: dict, tone: str = "dark", lim: dict = MATTE_LIMITS) -> bool:
    return bool(q["cc"] >= lim["cc_min"] and q["specks"] <= lim["specks_max"] and q["perim"] <= lim["perim_max"]
                and q["green"] <= lim["green_max"] and q["rect"] <= lim["rect_max"] and (tone != "dark" or q["pale"] <= lim["pale_max"]))


class Assets:
    def __init__(self, root: str, max_bg_noise: float = 10.0, min_w: int = 10):
        self.root = Path(root)
        meta = json.load(open(self.root / "crops.json"))
        ok = [m for m in meta if m.get("bg_noise", 0) <= max_bg_noise and m["w"] >= min_w and 0.08 < m["fill"] <= 0.7]   # fill > 0.7 = opaque rectangle with background pasted in (pale/green box halo)
        ok, self.matte_rejected = self._filter_mattes(ok)
        self.crops = {"dark": [m for m in ok if m["tone"] == "dark"], "light": [m for m in ok if m["tone"] == "light"]}
        self.videos = []
        for j in sorted((self.root / "bg_video").glob("*.json")):
            info = json.load(open(j))
            info["path"] = str(j.with_suffix(".mp4"))
            info["motion"] = [np.vstack([np.array(m), [0, 0, 1]]) for m in info["motion"]]
            self.videos.append(info)
        self._cache: dict[str, np.ndarray] = {}
        self._fcache = self._load_filter_cache()
        self.stills, self.n_stills_all = self._filter_stills()
        self.photos_skipped: list[str] = []
        self.photos = self._load_photos()

    # -- cut-out matte filter (cached in <assets>/.crop_quality_cache.json)
    def _filter_mattes(self, metas: list[dict]):
        cpath = self.root / ".crop_quality_cache.json"
        try:
            cache = json.load(open(cpath))
        except Exception:
            cache = {}
        dirty, keep, rejected = False, [], {}
        for m in metas:
            if m["w"] < MATTE_MIN_W:
                keep.append(m)
                continue
            f = self.root / "crops" / m["file"]
            try:
                st = f.stat()
            except OSError:
                keep.append(m)                               # missing file: fails later with a clear error
                continue
            e = cache.get(m["file"])
            if not (e and "rect" in e and e.get("mtime") == st.st_mtime and e.get("size") == st.st_size):
                img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                if img is None or img.ndim != 3 or img.shape[2] != 4:
                    keep.append(m)
                    continue
                e = dict(matte_quality(img, m.get("bg_ref", [255, 255, 255])), mtime=st.st_mtime, size=st.st_size)
                cache[m["file"]] = e
                dirty = True
            if matte_ok(e, m.get("tone", "dark")):
                keep.append(m)
            else:
                rejected[m["source"]] = rejected.get(m["source"], 0) + 1
        if dirty:
            try:
                tmp = self.root / f".crop_quality_cache.{os.getpid()}.tmp"
                json.dump(cache, open(tmp, "w"))
                os.replace(tmp, cpath)
            except OSError:
                pass
        if metas and not keep:
            print("[warn] matte filter rejected every cut-out; using all", flush=True)
            return metas, {}
        return keep, rejected

    # -- background image filters (cached in <assets>/.bg_filter_cache.json)
    def _load_filter_cache(self) -> dict:
        try:
            return json.load(open(self.root / ".bg_filter_cache.json"))
        except Exception:
            return {}

    def _stats(self, path: Path) -> dict:
        st = path.stat()
        key = f"{path.parent.name}/{path.name}"
        e = self._fcache.get(key)
        if e and e.get("mtime") == st.st_mtime and e.get("size") == st.st_size:
            return e
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            return dict(sky=0.0, lap=0.0, thumb=[0] * 144, mtime=st.st_mtime, size=st.st_size, bad=True)
        img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        m = sky_mask(img)
        mf = cv2.resize(m, (960, 540)) < 0.5
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        lv = float(lap[mf].var()) if mf.sum() > 500 else 1e3   # no non-sky part: nothing to be smeared
        th = cv2.resize(g, (16, 9), interpolation=cv2.INTER_AREA).astype(int).ravel().tolist()
        e = dict(sky=float(m.mean()), lap=lv, thumb=th, mtime=st.st_mtime, size=st.st_size)
        self._fcache[key] = e
        try:
            tmp = self.root / f".bg_filter_cache.{os.getpid()}.tmp"
            json.dump(self._fcache, open(tmp, "w"))
            os.replace(tmp, self.root / ".bg_filter_cache.json")
        except OSError:
            pass
        return e

    def _filter_stills(self, sky_lo=0.25, sky_hi=0.9, min_lap=8.0, dup_mad=6.0):
        files = sorted((self.root / "bg_still").glob("*.jpg"))
        cand = []
        for f in files:
            try:
                e = self._stats(f)
            except OSError:
                continue
            if e.get("bad") or not (sky_lo <= e["sky"] <= sky_hi) or e["lap"] < min_lap:
                continue
            cand.append((e["lap"], str(f), np.array(e["thumb"], np.float32)))
        kept = []
        for lap, f, th in sorted(cand, key=lambda t: -t[0]):      # sharpest of a near-duplicate cluster wins
            if all(np.abs(th - k[2]).mean() >= dup_mad for k in kept):
                kept.append((lap, f, th))
        out = sorted(k[1] for k in kept)
        if files and not out:
            print("[warn] still filter rejected everything; using all stills", flush=True)
            out = [str(f) for f in files]
        return out, len(files)

    def _load_photos(self) -> list[dict]:
        d = self.root / "bg_photo"
        if not d.is_dir():
            return []
        cats = {}
        sj = d / "sources.json"
        if sj.exists():
            try:
                cats = {m["file"]: m.get("category") for m in json.load(open(sj, encoding="utf-8"))}
            except Exception:
                print("[warn] bg_photo/sources.json unreadable; photos without category", flush=True)
        out = []
        hor = load_horizons()
        self.photos_skipped = []
        for f in sorted(d.glob("*.jpg")):
            try:
                e = self._stats(f)
            except OSError:
                continue
            if e.get("bad"):
                continue
            hz = hor.get(f.stem)
            if hz is not None and hz < MIN_HORIZON:
                self.photos_skipped.append(f"{f.name} (horizon {hz:.2f})")
                continue
            if hz is None and e["sky"] < 0.25:
                self.photos_skipped.append(f"{f.name} (sky_mask {e['sky']:.2f}, no horizon entry)")
            out.append(dict(path=str(f), category=cats.get(f.name), sky=e["sky"] if hz is None else hz, horizon=hz))
        return out

    def has_occluders(self, m: dict) -> bool:
        """Does the photo have trees/buildings near enough to hide a drone behind? (cached in <assets>/.bg_depth_score.json)"""
        from synth.depth import depth_for_photo, occluder_score
        f = Path(m["path"])
        fn = self.root / ".bg_depth_score.json"
        try:
            cache = json.load(open(fn))
        except Exception:
            cache = {}
        key = f.stem
        e = cache.get(key)
        if not e or e.get("mtime") != f.stat().st_mtime:
            e = dict(mtime=f.stat().st_mtime, score=occluder_score(depth_for_photo(f)))
            cache[key] = e
            try:
                tmp = self.root / f".bg_depth_score.{os.getpid()}.tmp"
                json.dump(cache, open(tmp, "w"))
                os.replace(tmp, fn)
            except OSError:
                pass
        return e["score"] >= 0.08 and f.stem.split("_")[0] in ("city", "forest")   # trees/buildings, not hillsides

    def photo_choices(self, categories) -> list[dict]:
        """Photos matching the category filter (mountain == mountains) with some sky for the drones."""
        def norm(x):
            return str(x).lower().rstrip("s")
        want = {norm(x) for x in categories or []}
        ok = [m for m in self.photos if (not want or norm(m["category"]) in want)]
        good = [m for m in ok if m["horizon"] is not None or 0.25 <= m["sky"] <= 0.97]
        if not good and ok:      # only unlisted photos with little sky_mask sky: take the 3 skyiest and say so
            ok = sorted(ok, key=lambda m: -m["sky"])[:3]
            print(f"[warn] no photo with sky >= 0.25 for {sorted(want) or 'all'}; using {[Path(m['path']).name for m in ok]}", flush=True)
            return ok
        return good

    def crop(self, m: dict) -> np.ndarray:
        if m["file"] not in self._cache:
            self._cache[m["file"]] = cv2.imread(str(self.root / "crops" / m["file"]), cv2.IMREAD_UNCHANGED)
        return self._cache[m["file"]]


# ---------------------------------------------------------------- backgrounds
class VideoBG:
    """Real background clip (drones painted out); ping-pong loop; returns frame + camera transform (3x3)."""

    def __init__(self, info: dict, n: int, rng: np.random.Generator):
        self.cap = cv2.VideoCapture(info["path"])
        total = info["n_frames"]
        start = int(rng.integers(0, max(total - n, 1)))
        # prefer segments that show sky (drones fly in the sky in fara's videos)
        cap = self.cap
        for _ in range(6):
            cand = int(rng.integers(0, max(total - n, 1)))
            fr = []
            for off in (0, min(n, total - cand) // 2):
                cap.set(cv2.CAP_PROP_POS_FRAMES, cand + off)
                ok, f = cap.read()
                if ok:
                    fr.append(float(sky_mask(f).mean()))
            if fr and min(fr) > 0.3:
                start = cand
                break
        # stream (no preload: a 20 s 1080p clip is ~3.6 GB in RAM per worker); caller caps n to the clip length
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self.n = min(n, total - start)
        mot = info["motion"]
        m0inv = np.linalg.inv(mot[start])
        self.T = [mot[start + i] @ m0inv for i in range(self.n)]
        self.name = info["name"]
        self.last = None

    def get(self, k: int):
        ok, f = self.cap.read()
        if ok:
            self.last = f
        return self.last, self.T[min(k, self.n - 1)]


class StillBG:
    """Still image + slow synthetic pan (camera transform) so the scene still moves like a handheld phone."""

    def __init__(self, path: str, n: int, rng: np.random.Generator):
        img = cv2.imread(path)
        s = max(W / img.shape[1], H / img.shape[0]) * 1.08
        img = cv2.resize(img, (int(img.shape[1] * s) + 1, int(img.shape[0] * s) + 1), interpolation=cv2.INTER_CUBIC)
        self.img = img
        self.ox, self.oy = (img.shape[1] - W) / 2, (img.shape[0] - H) / 2
        pan = np.cumsum(rng.normal(0, 0.6, (n, 2)), 0)
        pan = np.stack([np.convolve(pan[:, i], np.ones(15) / 15, "same") for i in range(2)], 1)
        pan = np.clip(pan, [-self.ox + 2, -self.oy + 2], [self.ox - 2, self.oy - 2])
        self.pan = pan
        self.name = Path(path).stem

    def get(self, k: int):
        dx, dy = self.pan[k]
        M = np.float32([[1, 0, -self.ox + dx], [0, 1, -self.oy + dy]])
        f = cv2.warpAffine(self.img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        T = np.eye(3)
        T[0, 2], T[1, 2] = dx, dy
        return f, T


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(sigma * 3) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, "valid") for i in range(x.shape[1])], 1)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shake_track(n: int, amp: float, rng: np.random.Generator, fps: int = 30, drift_px: float = 0.0,
                roll_deg: float = 0.0, pan_events_per_min: float = 0.0, pan_px: float = 0.0) -> np.ndarray:
    """Handheld model -> per-frame dx, dy (px), roll (deg): fast jitter (amp) + slow drift (random walk, low-passed,
    peak = drift_px) + slow roll (peak = roll_deg) + a few quick eased pans (bump of up to pan_px, then back)."""
    r = rng.normal(0, 1, (n + 10, 3))
    k = np.ones(5) / 5
    s = np.stack([np.convolve(r[:, i], k, "same") for i in range(3)], 1)[5:n + 5]
    out = s * [amp, amp, amp * 0.04]
    if drift_px > 0:
        d = _smooth(np.cumsum(rng.normal(0, 1, (n, 2)), 0), fps * 0.6)
        d -= d[0]
        out[:, :2] += d / max(np.abs(d).max(), 1e-6) * drift_px * rng.uniform(0.6, 1.0)
    if roll_deg > 0:
        d = _smooth(np.cumsum(rng.normal(0, 1, (n, 1)), 0), fps * 0.8)[:, 0]
        d -= d[0]
        out[:, 2] += d / max(np.abs(d).max(), 1e-6) * roll_deg * rng.uniform(0.6, 1.0)
    if pan_events_per_min > 0 and pan_px > 0:
        t = np.arange(n)
        for _ in range(int(rng.poisson(pan_events_per_min * n / fps / 60.0))):
            t0 = rng.uniform(0.05 * n, 0.9 * n)
            up, hold, back = rng.uniform(0.25, 0.7) * fps, rng.uniform(0.3, 1.0) * fps, rng.uniform(1.0, 2.0) * fps
            bump = _smoothstep((t - t0) / up) * (1 - _smoothstep((t - t0 - up - hold) / back))
            dx = pan_px * rng.uniform(0.5, 1.0) * (1 if rng.random() < 0.5 else -1)
            out[:, 0] += bump * dx
            out[:, 1] += bump * dx * 0.2 * rng.normal()
    return out


def fit_shake(track: np.ndarray, max_zoom: float = 1.25, min_zoom: float = 1.03):
    """-> (track', zoom): zoom-in just enough that roll + shift never expose the border; offsets are scaled
    down proportionally when more than max_zoom would be needed."""
    track = track.copy()
    ar = max(W / H, H / W)
    need_roll = ar * math.radians(float(np.abs(track[:, 2]).max()))
    if need_roll > (max_zoom - 1) * 0.6:
        track[:, 2] *= (max_zoom - 1) * 0.6 / need_roll
        need_roll = (max_zoom - 1) * 0.6
    need_off = max(2 * float(np.abs(track[:, 0]).max()) / W, 2 * float(np.abs(track[:, 1]).max()) / H)
    avail = max_zoom - 1 - need_roll
    if need_off > avail:
        track[:, :2] *= avail / need_off
        need_off = avail
    return track, max(min_zoom, 1 + need_roll + need_off + 0.002)


class PhotoBG:
    """Photo as a depth-layered 2.5D scene. A per-pixel depth map (synth/depth.py; sky = infinitely far, metres 5..400)
    gives a shift gain sh = (5 m / Z) ** 0.7 (0 = sky, 1 = nearest). Each frame the virtual camera pans/zooms a little and
    moves sideways: pixel shift = pan + parallax * sh. The displacement field is computed in the OUTPUT frame: the depth
    is first looked up through the global warp, dilated by the largest possible shift (nearest wins, so a foreground edge
    carries its own pixels and never drags its neighbour), then looked up again through the displacement. The final frame
    is ONE backward cv2.remap from an oversized cover crop, so there are no holes and no black borders; disoccluded strips
    are filled with the background just beside the foreground edge. T (for the drones) = the sky's motion (pan + zoom).
    self.sh_out = half-resolution shift-gain map of the current frame (output coordinates, before the handheld shake)."""
    SKY_MIN = 0.25
    SH_GAMMA = 0.7
    LEVELS = 12

    def __init__(self, path: str, n: int, rng: np.random.Generator, camera_move: float = 60.0,
                 horizon: float | None = None, depth: np.ndarray | None = None):
        img = cv2.imread(path)
        oh, ow = img.shape[:2]
        m = min(max(float(camera_move), 0.0), 70.0)             # limit: bigger moves open disocclusion strips
        t = np.linspace(0, 1, max(n, 2))[:n]
        nu, ph = rng.uniform(0.4, 0.9), rng.uniform(0, 6.28)
        f = np.sin(2 * math.pi * nu * t + ph) - math.sin(ph)
        ang = rng.uniform(-0.25, 0.25) + (0 if rng.random() < 0.5 else math.pi)
        vec = np.array([math.cos(ang), 0.3 * math.sin(ang)])
        self.par = (m / 2) * f[:, None] * vec[None]               # near-ground parallax shift (px)
        self.pan = 0.3 * self.par                                 # camera yaw: moves everything, sky included
        zmax = min(0.03, 0.008 + 0.00008 * m)
        z = 1 + zmax * (0.5 - 0.5 * np.cos(2 * math.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 1)))
        self.zoom = 1 + (z - z[0])
        tot = np.abs(self.pan) + np.abs(self.par)
        Wb, Hb = int(max(W * 1.15, W + 2 * (tot[:, 0].max() + 6))), int(max(H * 1.15, H + 2 * (tot[:, 1].max() + 6)))
        Wb, Hb = Wb // 2 * 2, Hb // 2 * 2
        sc = max(Wb / img.shape[1], Hb / img.shape[0])
        sw, sh_ = int(img.shape[1] * sc) + 1, int(img.shape[0] * sc) + 1
        img = cv2.resize(img, (sw, sh_), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        y0, x0 = (img.shape[0] - Hb) // 2, (img.shape[1] - Wb) // 2
        self.big = np.ascontiguousarray(img[y0:y0 + Hb, x0:x0 + Wb])
        self.cover = (ow, oh, sw, sh_, x0, y0)                    # original size, resized size, crop offset (scene mode)
        self.cb = np.array([Wb / 2, Hb / 2])
        # depth -> shift gain at half resolution, cropped exactly like the image
        if depth is None:
            from synth.depth import depth_for_photo
            depth = depth_for_photo(path)
        zm = rel_to_metres(depth)
        gain = np.where(np.isfinite(zm), np.minimum(Z_NEAR / np.maximum(zm, Z_NEAR), 1.0) ** self.SH_GAMMA, 0.0)
        gain = cv2.resize(gain.astype(np.float32), (sw // 2, sh_ // 2), interpolation=cv2.INTER_LINEAR)
        yh, xh = y0 // 2, x0 // 2
        self.sh_h = np.ascontiguousarray(gain[yh:yh + Hb // 2, xh:xh + Wb // 2])
        if self.sh_h.shape != (Hb // 2, Wb // 2):                  # rounding: pad by edge replication
            self.sh_h = cv2.copyMakeBorder(self.sh_h, 0, Hb // 2 - self.sh_h.shape[0], 0, Wb // 2 - self.sh_h.shape[1],
                                           cv2.BORDER_REPLICATE)
        # thin gaps in foliage/branches move WITH the tree: close them in the depth (large sky stays sky)
        self.sh_h = cv2.morphologyEx(self.sh_h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        self._grow_into_foliage()
        ml = sky_mask(self.big)
        self.sky_frac = float(ml.mean())
        if horizon is not None:                                   # hand-curated horizon: rows above = sky
            hor = float(horizon)
        else:
            sky_rows = np.where(ml.mean(1) > 0.5)[0]              # horizon: last mostly-sky row
            hor = float((sky_rows.max() + 1) / ml.shape[0]) if len(sky_rows) else 0.0
        self.n = n
        self.A0 = self._A(0)
        # low-res (240x135) sky mask in output coordinates at frame 0: where drones may fly
        if horizon is not None:      # drone band: rows above (horizon - 0.03) in output coordinates
            yh_ = (self.A0[1, 1] * hor * Hb + self.A0[1, 2]) / H - 0.03
            self.sky_out = np.repeat((np.arange(135)[:, None] / 135.0 < yh_).astype(np.float32), 240, 1)
        else:
            sky = cv2.GaussianBlur(cv2.resize(ml, (Wb, Hb), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
            sk = cv2.warpAffine(sky.astype(np.float32), self.A0, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
            self.sky_out = cv2.resize(sk, (240, 135), interpolation=cv2.INTER_AREA)
        nz = rng.normal(0, 1.6, (H + 64, W + 64, 3)).round().astype(np.int16)
        self.npos, self.nneg = np.clip(nz, 0, 255).astype(np.uint8), np.clip(-nz, 0, 255).astype(np.uint8)
        self.Wh, self.Hh = W // 2, H // 2
        self.ghx = (2 * np.arange(self.Wh, dtype=np.float32) + 0.5)
        self.ghy = (2 * np.arange(self.Hh, dtype=np.float32) + 0.5)
        self.gx, self.gy = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)   # base grid (1-D, cached)
        self.buf = np.empty((H, W), np.float32)
        self.mx, self.my = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
        self.hx, self.hy = np.empty((self.Hh, self.Wh), np.float32), np.empty((self.Hh, self.Wh), np.float32)
        self.sh_out = np.zeros((self.Hh, self.Wh), np.float32)
        self.rng = rng
        self.name = Path(path).stem
        # photo sharpness (Laplacian variance of the non-sky part) for matching the drone's blur
        g = cv2.cvtColor(self.big, cv2.COLOR_BGR2GRAY)
        mk = cv2.resize(self.sh_h, (g.shape[1], g.shape[0])) > 0.02
        lap = cv2.Laplacian(g, cv2.CV_32F)
        self.lap_var = float(lap[mk].var()) if mk.sum() > 500 else 50.0

    def _grow_into_foliage(self) -> None:
        """The depth model is blobby: thin tips/branches next to a near object still have sky depth and would stay behind
        when the tree moves (bent spires). Pixels whose colour differs from the local open-sky colour and that touch a near
        region take that region's gain (geodesic dilation, nearest wins)."""
        sh = self.sh_h
        im = cv2.resize(self.big, (sh.shape[1], sh.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
        sky = cv2.erode((sh < 0.005).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        if sky.sum() < 200:
            return
        num = cv2.GaussianBlur(im * sky[..., None], (0, 0), 18)
        den = cv2.GaussianBlur(sky, (0, 0), 18)[..., None]
        ref = num / np.maximum(den, 1e-3)
        ok = den[..., 0] > 0.02                                    # reference known here
        diff = np.abs(cv2.GaussianBlur(im, (0, 0), 0.8) - ref).max(2)
        notsky = (diff > 5.5) & ok
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        for _ in range(8):
            gd = cv2.dilate(sh, ker)
            cand = (sh < 0.02) & notsky & (gd > 0.02)
            if not cand.any():
                break
            sh = np.where(cand, gd, sh)
        # rigid layers: quantise the gain (smoothed first) so a tree/building moves as one plane instead of leaning
        lv = np.array([0, 0.06, 0.12, 0.2, 0.3, 0.45, 0.65, 1.0], np.float32)
        sm = cv2.medianBlur(sh.astype(np.float32), 5) if False else cv2.GaussianBlur(sh.astype(np.float32), (0, 0), 3)
        q = lv[np.abs(sm[..., None] - lv).argmin(2)]
        q[sh < 0.002] = 0.0
        self.sh_h = np.ascontiguousarray(q.astype(np.float32))

    def _A(self, k: int) -> np.ndarray:
        """Sky (far) transform: big-image coords -> output."""
        k = min(k, self.n - 1)
        z = float(self.zoom[k])
        sx, sy = self.pan[k]
        return np.array([[z, 0, W / 2 + sx - z * self.cb[0]], [0, z, H / 2 + sy - z * self.cb[1]]])

    def get(self, k: int):
        k = min(k, self.n - 1)
        A = self._A(k)
        z = float(self.zoom[k])
        px, py = self.par[k]
        panx, pany = self.pan[k]
        # nearest-wins ray march in the output frame: g* = largest gain g with sh(x - c*g) >= g (c = shift per unit gain).
        # Evaluated on L levels with cheap affine warps, then refined by linear interpolation between two levels.
        c = np.array([px / (2 * z) / 2, py / (2 * z) / 2])                      # half-res source px per unit gain
        a0 = 1.0 / z
        bx = ((0.5 - W / 2 - panx) / z + self.cb[0]) / 2 - 0.5
        by = ((0.5 - H / 2 - pany) / z + self.cb[1]) / 2 - 0.5
        L = self.LEVELS

        def look(g):
            M = np.float32([[a0, 0, bx - c[0] * g], [0, a0, by - c[1] * g]])
            return cv2.warpAffine(self.sh_h, M, (self.Wh, self.Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        idx = np.zeros((self.Hh, self.Wh), np.float32)
        for l in range(1, L + 1):
            g = l / L
            idx = np.where(look(g) >= g, np.float32(l), idx)
        g0, g1 = idx / L, np.minimum(idx + 1, L) / L
        fa = np.empty_like(idx)
        fb = np.empty_like(idx)
        # per-pixel shifted lookups at g0 / g1 (maps because the shift varies per pixel)
        base_x = (np.arange(self.Wh, dtype=np.float32) * a0 + bx).astype(np.float32)
        base_y = (np.arange(self.Hh, dtype=np.float32) * a0 + by).astype(np.float32)
        for gg, dst in ((g0, fa), (g1, fb)):
            mxh = base_x[None, :] - gg * np.float32(c[0])
            myh = base_y[:, None] - gg * np.float32(c[1])
            dst[...] = cv2.remap(self.sh_h, mxh, myh, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - gg
        t = np.where(fa - fb > 1e-6, fa / np.maximum(fa - fb, 1e-6), 0.0)
        gstar = np.where(idx >= L, np.float32(1.0), g0 + np.clip(t, 0, 1) / L).astype(np.float32)
        # a "root" that is only a jump in the depth map (stretched edge pixels) is a disocclusion hole: show the far layer
        mxh = base_x[None, :] - gstar * np.float32(c[0])
        myh = base_y[:, None] - gstar * np.float32(c[1])
        chk = cv2.remap(self.sh_h, mxh, myh, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gstar = np.where(np.abs(chk - gstar) > 0.12, np.float32(0.0), gstar).astype(np.float32)
        self.sh_out = gstar
        d = cv2.resize(self.sh_out, (W, H), interpolation=cv2.INTER_LINEAR)
        # full-res map = base grid / z + const - shift * gain
        rowx = ((self.gx - (W / 2 + panx)) / z + self.cb[0]).astype(np.float32)
        rowy = ((self.gy - (H / 2 + pany)) / z + self.cb[1]).astype(np.float32)
        np.multiply(d, np.float32(px / z), out=self.buf)
        np.subtract(rowx[None, :], self.buf, out=self.mx)
        np.multiply(d, np.float32(py / z), out=self.buf)
        np.subtract(rowy[:, None], self.buf, out=self.my)
        out = cv2.remap(self.big, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ox, oy = self.rng.integers(0, 64, 2)
        out = cv2.subtract(cv2.add(out, self.npos[oy:oy + H, ox:ox + W]), self.nneg[oy:oy + H, ox:ox + W])
        T = np.vstack([A, [0, 0, 1]]) @ np.linalg.inv(np.vstack([self.A0, [0, 0, 1]]))
        return out, T


def sky_mask(frame: np.ndarray) -> np.ndarray:
    """Soft 0..1 mask of open sky (smooth, bright, connected to the top). Trees/buildings/ground -> 0."""
    g = cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    tex = cv2.GaussianBlur(np.hypot(gx, gy), (5, 5), 1.5)
    smooth = (tex < 6.0).astype(np.uint8)
    n, lab = cv2.connectedComponents(smooth)
    top = set(np.unique(lab[0][smooth[0] > 0]).tolist()) - {0}
    m = np.isin(lab, list(top)).astype(np.float32) if top else np.ones_like(g)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 0.5)  # low-res (240x135); sample ROIs with mask_roi()


def mask_roi(mlow: np.ndarray, x0: int, y0: int, pw: int, ph: int) -> np.ndarray:
    """Full-res ROI (pw x ph at x0, y0) of a low-res mask, bilinear."""
    sx, sy = W / mlow.shape[1], H / mlow.shape[0]
    M = np.float32([[1 / sx, 0, (x0 + 0.5) / sx - 0.5], [0, 1 / sy, (y0 + 0.5) / sy - 0.5]])
    return cv2.warpAffine(mlow, M, (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- drones
class Drone:
    def __init__(self, tid: int, c: dict, crop_meta: dict, rng: np.random.Generator, z_range, sky=None):
        self.id, self.rng, self.c = tid, rng, c
        self.v_min = float(c.get("v_min", 0.09 * H))   # keep inside-points off the top edge (after shake)
        self.plan, self.hold, self.pb, self.pb_frame, self.pb_done = [], 0, False, 0, False
        self.sky = sky                                # low-res sky mask: inside points stay in the open sky
        if sky is not None:                           # per column: lowest row of the sky connected to the top
            below = sky <= 0.6
            first = np.where(below.any(0), below.argmax(0), sky.shape[0])
            self.sky_lim = first / sky.shape[0] * H
        self.meta = crop_meta
        self.size_m = float(rng.uniform(0.28, 0.45))
        self.zmin, self.zmax = z_range
        self.depth = c.get("depth_change")            # None = legacy: every goal at a random z in the full range
        self.logz_c = float(rng.uniform(math.log(self.zmin), math.log(self.zmax)))
        self.vmax = c["speed_mps"] * float(rng.uniform(0.6, 1.0))
        self.amax = 4.0
        self.pos = self._inside_point()
        self.vel = np.zeros(3)
        self.goal = self._inside_point()
        self.flip = bool(rng.random() < 0.5)
        self.base_rot = float(rng.uniform(-15, 15))  # Novikov et al.: +-15 deg rotations of the cut-outs
        self.soft = bool(rng.random() < c.get("soft_share", 0.1))  # Novikov et al. blur 30 % of cut-outs
        self.mode, self.timer = "in", 0
        self.roll = 0.0
        self.jit = np.zeros(3)
        self.labelled = False

    def _inside_point(self, u=None, v=None):
        if u is None and v is None and self.sky is not None:
            u = self.rng.uniform(0.08 * W, 0.92 * W)
            vlim = float(np.clip(self.sky_lim[min(int(u / W * 240), 239)], 0.12 * H, 0.70 * H))
            lo = max(0.05 * H, self.v_min)
            v = self.rng.uniform(lo, max(vlim - 0.02 * H, lo + 0.03 * H))
        u = self.rng.uniform(0.08 * W, 0.92 * W) if u is None else u
        v = self.rng.uniform(max(0.06 * H, self.v_min), 0.70 * H) if v is None else v
        z = self._pick_z()
        return np.array([(u - CX) * z / F_PX, (v - CY) * z / F_PX, z])

    def _pick_z(self) -> float:
        """Goal distance. depth_change 0 = stay at the drone's own distance, 1 = anywhere in the clip's z range."""
        lo, hi = math.log(self.zmin), math.log(self.zmax)
        if self.depth is None:
            return math.exp(self.rng.uniform(lo, hi))
        span = float(np.clip(self.depth, 0, 1)) * (hi - lo)
        a = float(np.clip(self.logz_c - span / 2, lo, hi - span))
        return math.exp(a + span * float(self.rng.random()))

    def project(self):
        x, y, z = self.pos
        return CX + F_PX * x / z, CY + F_PX * y / z, F_PX * self.size_m / z

    def start_exit(self):
        u, v, s = self.project()
        side = self.rng.choice(["l", "r"])          # never off the top edge
        tu = {"l": -0.15 * W, "r": 1.15 * W}[side]
        tv = v
        z = self.pos[2]
        self.goal = np.array([(tu - CX) * z / F_PX, (tv - CY) * z / F_PX, z])
        self.mode = "leaving"
        self.out_frames = int(self.rng.uniform(self.c["exit_seconds_min"], self.c["exit_seconds_max"]) * self.c["fps"])

    def step(self, dt: float, k: int):
        u, v, s = self.project()
        visible = -s < u < W + s and -s < v < H + s
        if self.mode == "leaving" and not visible:
            self.mode, self.timer = "out", self.out_frames
        if self.mode == "out":
            self.timer -= 1
            if self.timer <= 0:
                self.mode = "in"
                self.goal = self._inside_point()
        vmax = self.vmax * (1.6 if self.mode == "leaving" else 1.0)
        if self.plan and self.mode == "in":           # scripted pass-behind: go there, hover hidden, go on
            self.goal = self.plan[0][0]
        d = self.goal - self.pos
        dist = float(np.linalg.norm(d))
        hovering = False
        if self.plan and self.mode == "in":
            if dist < max(1.0, 0.04 * self.goal[2]):
                if self.hold < self.plan[0][1]:
                    self.hold += 1
                    hovering = True
                else:
                    self.plan.pop(0)
                    self.hold = 0
        elif self.mode == "in" and dist < 1.0:
            self.goal = self._inside_point()
            d = self.goal - self.pos
            dist = float(np.linalg.norm(d))
        desired = d / max(dist, 1e-6) * vmax * min(1.0, dist / 3.0)
        desired[2] *= 1.0 if self.plan else 0.5
        if self.mode == "out" or hovering:
            desired = np.zeros(3)
        acc = (desired - self.vel) / dt
        na = float(np.linalg.norm(acc))
        if na > self.amax:
            acc *= self.amax / na
        self.jit = 0.92 * self.jit + self.rng.normal(0, 0.08, 3)  # hover jitter (OU noise)
        self.vel = self.vel + acc * dt
        self.pos = self.pos + (self.vel + self.jit) * dt
        lim = (0.8, 1.2) if self.depth is None else (1.0, 1.0)
        self.pos[2] = float(np.clip(self.pos[2], self.zmin * lim[0], self.zmax * lim[1]))
        self.roll = 0.85 * self.roll + 0.15 * float(np.clip(acc[0] / 9.81 * 57.3, -25, 25))  # bank tilt


ALPHA_TIGHT = (0.35, 0.9)
RIM_KEY = (0.55, 0.85)          # rim pixels darker than 0.55 x old background stay, brighter than 0.85 x go


def line_kernel(length: float, angle_deg: float) -> np.ndarray:
    n = max(3, int(round(length))) | 1
    k = np.zeros((n, n), np.float32)
    cv2.line(k, (0, n // 2), (n - 1, n // 2), 1, 1)
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n // 2, n // 2), angle_deg, 1), (n, n))
    return k / max(k.sum(), 1e-6)


def scene_metres(sh_roi: np.ndarray) -> np.ndarray:
    """Shift-gain map (0 = sky) -> scene depth in metres (sky -> huge). Inverse of the PhotoBG gain (5 m / Z) ** 0.7."""
    return Z_NEAR * np.power(np.maximum(sh_roi, 1e-6), -1.0 / PhotoBG.SH_GAMMA)


def soft_occlusion(z_scene: np.ndarray, z_drone: float) -> np.ndarray:
    """1 = drone in front of the scene, 0 = hidden behind it; soft over +-softness/2 metres (thin branches cover partly)."""
    soft = max(0.5, 0.12 * z_drone)
    return np.clip((z_scene - z_drone) / soft + 0.5, 0.0, 1.0).astype(np.float32)


def render_drone(frame, crop, meta, cx, cy, wpx, angle, vel_px, d: Drone, c, z, occl_mask, rng,
                 scene=None, lap_ref=None, occ_fn=None):
    """Composite one drone; return GT box (l, t, w, h) of the sharp visible body, or None.
    occl_mask: low-res sky mask (video/still backgrounds); scene: low-res shift-gain map of the photo scene (photo
    backgrounds, depth based occlusion by trees/buildings); lap_ref: Laplacian variance of the photo (sharpness match).
    occ_fn(x0, y0, pw, ph) -> (occluder, info) (scene mode): applied AFTER motion blur and feather, so a branch in front
    of a moving drone stays sharp; sets d.vis_frac, d.occ_id, d.leak, d.px_leak, d.px_vis."""
    ch0, cw0 = crop.shape[:2]
    wpx = max(wpx, 3.0)
    s = wpx / cw0
    nw, nh = max(int(round(cw0 * s)), 2), max(int(round(ch0 * s)), 2)
    patch = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if d.flip:
        patch = patch[:, ::-1]
    patch = np.array(patch)
    patch[0, :, 3] = patch[-1, :, 3] = patch[:, 0, 3] = patch[:, -1, 3] = 0       # no opaque crop border (pale rectangle halo)
    # rotate (base +-15 deg + bank tilt) on an expanded canvas
    pad = int(max(nw, nh) * 0.3) + 2
    patch = cv2.copyMakeBorder(np.ascontiguousarray(patch), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    R = cv2.getRotationMatrix2D((patch.shape[1] / 2, patch.shape[0] / 2), angle, 1.0)
    patch = cv2.warpAffine(patch, R, (patch.shape[1], patch.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    rgb = patch[..., :3].astype(np.float32)
    a = patch[..., 3].astype(np.float32) / 255.0
    # tighten the matte: the soft outer rim of the cut-outs is mostly old background (pale halo on a blue sky)
    a = np.clip((a - ALPHA_TIGHT[0]) / (ALPHA_TIGHT[1] - ALPHA_TIGHT[0]), 0.0, 1.0)
    if meta.get("tone", "dark") == "dark" and RIM_KEY:
        # luma key against the cut-out's old background, in the outer band of the matte only: many mattes keep an
        # opaque ring of the old pale sky around the dark body (pale/pink outline on a blue or dark sky)
        bl = float(np.maximum(np.array(meta["bg_ref"], np.float32), 1.0) @ np.array([0.114, 0.587, 0.299], np.float32))
        lum = rgb @ np.array([0.114, 0.587, 0.299], np.float32)
        key = np.clip((RIM_KEY[1] * bl - lum) / ((RIM_KEY[1] - RIM_KEY[0]) * bl), 0.0, 1.0)
        kk = max(3, int(round(0.12 * wpx))) | 1
        inner = cv2.erode((a > 0.5).astype(np.uint8), np.ones((kk, kk), np.uint8)) > 0
        a = a * np.where(inner, 1.0, key).astype(np.float32)
    # decontaminate edge colours: partly transparent pixels take the colour of the solid interior (no bright/dark fringe)
    core = cv2.erode((a > 0.92).astype(np.float32), np.ones((3, 3), np.uint8))
    if core.sum() > 4:
        den = cv2.GaussianBlur(core, (0, 0), 3.0)
        inner = cv2.GaussianBlur(rgb * core[..., None], (0, 0), 3.0) / np.maximum(den[..., None], 1e-3)
        # the partly transparent rim, plus opaque rim pixels whose colour is far from the interior (contaminated).
        # Opaque thin parts (arms, props, legs) keep their own pixels: replacing everything outside the eroded core
        # smeared them into a soft blob (measured: edge sharpness 0.33 -> 0.38)
        dl = np.abs((rgb - inner).mean(2))
        mix = np.maximum(np.clip((0.92 - a) / 0.25, 0, 1), (core < 0.5) * np.clip((dl - 25) / 25, 0, 1))
        rgb = rgb + (inner - rgb) * (mix * (den > 0.003))[..., None]
    ph, pw = a.shape
    x0, y0 = int(round(cx - pw / 2)), int(round(cy - ph / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + pw, W), min(y0 + ph, H)
    if xb - xa < 1 or yb - ya < 1:
        return None
    # local colour around the drone (ring 2x size); haze uses the scene's own sky colour near the drone
    r = int(max(pw, ph))
    X0, Y0, X1, Y1 = max(x0 - r, 0), max(y0 - r, 0), min(x0 + pw + r, W), min(y0 + ph + r, H)
    ring = frame[Y0:Y1:2, X0:X1:2].reshape(-1, 3)
    local = np.median(ring, 0).astype(np.float32)
    haze_col = local
    if scene is not None:
        sg = mask_roi(scene, X0, Y0, X1 - X0, Y1 - Y0)[::2, ::2].reshape(-1)
        sky_px = sg < 0.01
        if sky_px.sum() > 20 and len(sky_px) == len(ring):
            haze_col = np.median(ring[sky_px], 0).astype(np.float32)
    ref = np.maximum(np.array(meta["bg_ref"], np.float32), 1.0)
    wl = np.array([0.114, 0.587, 0.299], np.float32)
    lr = float(np.clip((local @ wl) / (ref @ wl), 0.5, 2.0))
    ratio = lr * np.clip((local / ref) / lr, 0.7, 1.4) ** 0.3          # mostly brightness, a little colour cast
    rgb *= ratio                                                         # colour/brightness match (2604.19999)
    t = math.exp(-c["haze_beta"] * z)                                    # atmospheric haze
    cam = c["camouflage"]
    t *= 1.0 - float(c.get("air_light", 0.0))                           # veiling glare: real drones are never pure black
    rgb = rgb * t * (1 - cam) + haze_col * (1 - t * (1 - cam))
    if d.soft:
        rgb = cv2.GaussianBlur(rgb, (0, 0), 0.7)
    if lap_ref is not None and a.sum() > 12:                             # match the photo's own sharpness
        gy = (rgb @ wl)
        for sg_ in (0.0, 0.5, 0.8, 1.1, 1.5):
            gb = cv2.GaussianBlur(gy, (0, 0), sg_) if sg_ else gy
            if float(cv2.Laplacian(gb, cv2.CV_32F)[a > 0.5].var()) <= 1.3 * lap_ref:
                break
        if sg_ > 0:
            pm = cv2.GaussianBlur(rgb * a[..., None], (0, 0), sg_)
            a = cv2.GaussianBlur(a, (0, 0), sg_)
            rgb = pm / np.maximum(a[..., None], 1e-4)
    a_sharp = a.copy()
    if occ_fn is not None:
        pass
    elif scene is not None:
        zs = scene_metres(mask_roi(scene, x0, y0, pw, ph))
        a = a * soft_occlusion(zs, z)
        a_sharp = a.copy()
    elif occl_mask is not None:
        a = a * mask_roi(occl_mask, x0, y0, pw, ph)
        a_sharp = a.copy()
    # motion blur along the image velocity (premultiplied)
    L = float(np.hypot(*vel_px)) * c["motion_blur"]
    if L > 1.5:
        k = line_kernel(L, -math.degrees(math.atan2(vel_px[1], vel_px[0])))
        pm = rgb * a[..., None]
        pm = cv2.filter2D(pm, -1, k, borderType=cv2.BORDER_CONSTANT)
        a = cv2.filter2D(a, -1, k, borderType=cv2.BORDER_CONSTANT)
        rgb = pm / np.maximum(a[..., None], 1e-4)
    a = cv2.GaussianBlur(a, (0, 0), 0.7 if wpx >= 12 else float(rng.uniform(0.3, 0.5)))   # ~0.7 px feather
    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    if occ_fn is not None:
        occ, info = occ_fn(x0, y0, pw, ph)
        a_pre = a.copy()
        pre = max(float(a_pre.sum()), 1e-6)
        a = a * (1.0 - occ)
        a_sharp = a_sharp * (1.0 - occ)
        d.vis_frac = float(a.sum()) / pre if pre > 1e-3 else 1.0          # nothing drawn: nothing hidden
        ids, wt = info["ids"], a_pre * occ
        sel = ids >= 0
        if sel.any() and wt[sel].sum() > 1e-6:
            u_, inv = np.unique(ids[sel], return_inverse=True)
            d.occ_id = int(u_[np.bincount(inv, weights=wt[sel]).argmax()])
        d.leak = float((a * info["core"]).sum()) / pre
    roi = frame[ya:yb, xa:xb].astype(np.float32)
    aa = a[sl][..., None]
    # sensor noise matched to the background
    hp = roi - cv2.GaussianBlur(roi, (0, 0), 1.5)
    sig = float(np.clip(hp.std(), 0.8, 8.0))
    out = aa * (rgb[sl] + rng.normal(0, sig, rgb[sl].shape)) + (1 - aa) * roi
    new = np.clip(out, 0, 255).astype(np.uint8)
    if occ_fn is not None:            # pixel check: which pixels did this drone actually change?
        changed = np.abs(new.astype(np.int16) - frame[ya:yb, xa:xb].astype(np.int16)).sum(2) > 6
        foot = max(int(np.count_nonzero(a_pre[sl] > 0.3)), 1)
        d.px_leak = float(np.count_nonzero(changed & info["core"][sl])) / foot
        d.px_vis = float(np.count_nonzero(changed & (a_pre[sl] > 0.3))) / foot
    frame[ya:yb, xa:xb] = new
    # GT box from the sharp (unblurred) alpha after occlusion = the visible part only
    full = a_sharp
    ys, xs = np.nonzero(full > 0.3)
    if len(xs) == 0:
        return None
    full_area = (np.count_nonzero(patch[..., 3] > 76))
    l, tt = x0 + xs.min(), y0 + ys.min()
    rr, bb = x0 + xs.max() + 1, y0 + ys.max() + 1
    L_, T_, R_, B_ = max(l, 0), max(tt, 0), min(rr, W), min(bb, H)
    if R_ - L_ < 3 or B_ - T_ < 2:
        return None
    vis = full[max(T_ - y0, 0):B_ - y0, max(L_ - x0, 0):R_ - x0]
    need = 0.15 if d.labelled else 0.3        # hysteresis: no flicker at the edge of an occluder
    if np.count_nonzero(vis > 0.3) < need * max(full_area, 1):
        return None
    return float(L_), float(T_), float(R_ - L_), float(B_ - T_)


def find_hide_spot(sh_low: np.ndarray, z_cur: float, rng: np.random.Generator, size_m: float):
    """Where can a drone vanish behind the scene? sh_low = 135x240 shift-gain map in OUTPUT coordinates.
    Tries drone depths from its own z up to 4x (max 70 m) and takes the smallest one for which an object nearer than
    0.8 * z has a solid interior (drone half size + margin). -> (u, v, z, exit_uv | None) in output px, or None."""
    zs = scene_metres(sh_low)
    for fac in (1.0, 1.4, 2.0, 2.8, 4.0):
        zd = max(z_cur * fac, 6.0)
        if zd > 70:
            break
        M = zs < zd * 0.8
        M[:int(0.10 * 135)] = False
        M[int(0.88 * 135):] = False
        M[:, :int(0.06 * 240)] = False
        M[:, int(0.94 * 240):] = False
        if not M.any():
            continue
        dt = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 3)
        need = (F_PX * size_m / zd * 0.6 + 14) / (W / 240)
        ys, xs = np.nonzero((dt >= need) & (dt >= 0.75 * dt.max()))
        if len(xs) < 2:
            continue
        i = int(rng.integers(len(xs)))
        u, v = (xs[i] + 0.5) * W / 240, (ys[i] + 0.5) * H / 135
        free = (zs > zd * 1.3)
        free[:int(0.10 * 135)] = False
        free[int(0.65 * 135):] = False
        free[:, :int(0.06 * 240)] = False
        free[:, int(0.94 * 240):] = False
        fy, fx = np.nonzero(free)
        ex = None
        if len(fx):
            dd = np.hypot((fx + 0.5) * W / 240 - u, (fy + 0.5) * H / 135 - v)
            ok = np.nonzero((dd > 150) & (dd < 700))[0]
            if len(ok):
                j = int(ok[int(rng.integers(len(ok)))])
                ex = ((fx[j] + 0.5) * W / 240, (fy[j] + 0.5) * H / 135)
        return float(u), float(v), float(zd), ex
    return None


# ---------------------------------------------------------------- distractors / weather
class Bird:
    def __init__(self, rng):
        self.rng = rng
        self.p = np.array([rng.uniform(0, W), rng.uniform(0.05 * H, 0.6 * H)])
        sp = rng.uniform(3, 9)
        ang = rng.uniform(-0.4, 0.4) + (0 if rng.random() < 0.5 else math.pi)
        self.v = np.array([math.cos(ang) * sp, math.sin(ang) * sp])
        self.size = rng.uniform(6, 22)
        self.phase = rng.uniform(0, 6.28)
        self.rate = rng.uniform(0.4, 0.9)

    def draw(self, frame, k):
        self.p += self.v + self.rng.normal(0, 0.5, 2)
        if not (-50 < self.p[0] < W + 50):
            self.p[0] = W + 40 if self.p[0] < 0 else -40
        flap = math.sin(self.phase + k * self.rate) * 0.6
        s = self.size
        x, y = self.p
        pts = np.array([[x - s, y - s * flap], [x, y], [x + s, y - s * flap]], np.int32)
        cv2.polylines(frame, [pts], False, (40, 40, 45), max(1, int(s / 7)), cv2.LINE_AA)


def weather_layer(frame, kind, k, state, rng):
    if kind == "fog":
        if "fog" not in state:
            n = cv2.resize(rng.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            state["fog"] = (0.25 + 0.25 * np.clip(n, 0, 1))[..., None]
            state["fogc"] = np.array([205, 205, 210], np.float32)
        f = state["fog"]
        return (frame * (1 - f) + state["fogc"] * f).astype(np.uint8)
    if kind in ("rain", "snow"):
        if "drops" not in state:
            m = 900 if kind == "rain" else 600
            state["drops"] = np.c_[rng.uniform(0, W, m), rng.uniform(0, H, m), rng.uniform(0.5, 1.0, m)]
        d = state["drops"]
        over = frame.copy()
        if kind == "rain":
            d[:, 0] += 4 * d[:, 2]
            d[:, 1] += 45 * d[:, 2]
            for x, y, z in d:
                cv2.line(over, (int(x), int(y)), (int(x - 4 * z), int(y - 30 * z)), (210, 210, 215), 1)
            alpha = 0.35
        else:
            d[:, 0] += rng.normal(0, 1.2, len(d))
            d[:, 1] += 3 * d[:, 2]
            for x, y, z in d:
                cv2.circle(over, (int(x), int(y)), max(1, int(2.5 * z)), (245, 245, 245), -1)
            alpha = 0.7
        d[:, 0] %= W
        d[:, 1] %= H
        return cv2.addWeighted(over, alpha, frame, 1 - alpha, 0)
    return frame


# ---------------------------------------------------------------- one clip
def make_clip(job: dict) -> dict:
    """Render one clip; if the ffmpeg pipe dies (e.g. low RAM), redo the clip with the OpenCV writer."""
    try:
        return _make_clip(job)
    except (OSError, BrokenPipeError) as e:
        if job.get("writer", "ffmpeg") != "ffmpeg":
            raise
        print(f"[warn] {job['name']}: ffmpeg writer failed ({e}); retrying with OpenCV writer", flush=True)
        return _make_clip(dict(job, writer="cv2"))


def _make_clip(job: dict) -> dict:
    assets = Assets(job["assets"])
    rng = np.random.default_rng(job["seed"])
    c = sample_conditions(job["preset"], rng, job.get("overrides"))
    fps = c["fps"]
    n = int(round(c["seconds"] * fps))
    name = job["name"]
    out = Path(job["out"]) / "clips" / name
    (out / "preview").mkdir(parents=True, exist_ok=True)

    if c["background"] == "scene":
        if assets.photos:
            from synth.compose_scene import make_scene_clip
            return make_scene_clip(job, c, assets, rng)
        print(f"[warn] {job['name']}: no photos for scene mode; using another background", flush=True)
        c["background"] = "video" if assets.videos else "still"
    if c["background"] == "photo":
        photos = assets.photo_choices(c["photo_category"])
        if any(c["pass_behind_drones"]):      # pass-behind clips need trees/buildings near enough to hide behind
            photos = [m for m in photos if assets.has_occluders(m)] or photos
        if photos:
            if "idx" in job:     # no repeats within a run: permute the pool with the run seed, index by clip number
                perm = np.random.default_rng(job.get("run_seed", 0)).permutation(len(photos))
                m = photos[int(perm[job["idx"] % len(photos)])]
            else:
                m = photos[int(rng.integers(len(photos)))]
            bg = PhotoBG(m["path"], n, rng, c["camera_move"], m.get("horizon"))
            c["photo_category_used"] = m["category"]
        else:
            print(f"[warn] {job['name']}: no photos in bg_photo (or none match {c['photo_category']}); "
                  "using another background", flush=True)
            c["background"] = "video" if assets.videos else "still"
    if c["background"] == "still" and not assets.stills and assets.videos:
        print(f"[warn] {job['name']}: no stills in assets; using a video background", flush=True)
        c["background"] = "video"
    if c["background"] == "photo":
        pass
    elif c["background"] == "video" and assets.videos:
        info = assets.videos[int(rng.integers(len(assets.videos)))]
        n = min(n, info["n_frames"])
        bg = VideoBG(info, n, rng)
        n = bg.n
        c["seconds"] = round(n / fps, 1)
    else:
        bg = StillBG(assets.stills[int(rng.integers(len(assets.stills)))], n, rng)
        c["background"] = "still"
    c["background_name"] = bg.name
    shake, zoom_s = fit_shake(shake_track(n, c["shake_px"], rng, fps, c["drift_px"], c["roll_deg"],
                                          c["pan_events_per_min"], c["pan_px"]))
    # lowest top-edge excursion of a world point (shake dy, roll at the side, pan margin) -> inside points stay >= 0.09 H
    lo2 = float(np.min(shake[:, 1] - np.abs(np.radians(shake[:, 2])) * W / 2)) - 25.0
    c["v_min"] = float(np.clip(H / 2 + (0.09 * H - H / 2 - lo2) / zoom_s, 0.06 * H, 0.45 * H))

    # drones: depth range from the size knob (clip target size; individual drones 0.5x-2x around it)
    lo, hi = c["size_px_range"]
    drones = []
    lookalike_meta = None
    for i in range(c["n_drones"]):
        tone = "light" if rng.random() < c["light_share"] and assets.crops["light"] else "dark"
        pool = assets.crops[tone] or assets.crops["dark"]
        # prefer crops at least ~as wide as the drone will be drawn (upscaling blurs; real drones are sharp)
        # crop_sources / crop_min_sharpness (preset knobs): only clean, sharp cut-outs, e.g. for the watchable demo
        srcs, min_sh = c.get("crop_sources") or [], float(c.get("crop_min_sharpness", 0.0) or 0.0)
        good = [m for m in pool if (not srcs or any(m["source"].startswith(s_) for s_ in srcs))
                and m["sharpness"] >= min_sh] or pool
        big = [m for m in good if m["w"] >= 0.8 * c["size_px"]] or good
        meta = lookalike_meta if (c["lookalike"] and lookalike_meta) else big[int(rng.integers(len(big)))]
        lookalike_meta = lookalike_meta or meta
        s_lo, s_hi = max(lo, c["size_px"] * 0.5), min(hi, c["size_px"] * 2.0)
        s_hi = max(min(s_hi, 1.25 * meta["w"]), s_lo * 1.05)       # never draw a cut-out much above its own resolution
        size_m = 0.36
        zr = (F_PX * size_m / s_hi, F_PX * size_m / max(s_lo, 1.0))
        drones.append(Drone(i + 1, c, meta, rng, zr, getattr(bg, "sky_out", None)))
    photo = c["background"] == "photo"
    for d_, fl in zip(drones, c["pass_behind_drones"]):
        d_.pb = bool(fl and photo)
        if d_.pb:
            d_.pb_frame = int(rng.uniform(0.08, 0.4) * n)
    hid_events = []
    # crossings: pairs swap places a few times per clip
    cross_frames = set()
    if c["crossing"] and len(drones) >= 2:
        cross_frames = {int(x) for x in rng.uniform(fps, max(n - 2 * fps, fps + 1), max(1, int(c["seconds"] // 5)))}
    exit_p = c["exit_rate_per_min"] / (60.0 * fps)
    birds = [Bird(rng) for _ in range(c["birds"])]
    wstate: dict = {}

    vw = VideoOut(out / "clip.mp4", fps, job.get("writer", "ffmpeg") == "ffmpeg")
    gt_lines = []
    yolo_dir = Path(job["out"]) / "yolo"
    preview_at = set(np.linspace(0, n - 1, 10).astype(int).tolist())
    occl_z = None
    mask_prev = None
    prev_px = {}
    lut = np.clip(np.arange(256) * c["brightness"], 0, 255).astype(np.uint8)
    for k in range(n):
        frame, T = bg.get(k)
        dx, dy, da = shake[k]
        S = cv2.getRotationMatrix2D((W / 2, H / 2), da, zoom_s)
        S[:, 2] += (dx, dy)
        frame = cv2.warpAffine(frame, S, (W, H), borderMode=cv2.BORDER_REFLECT)
        frame = cv2.LUT(frame, lut)
        Tf = np.vstack([S, [0, 0, 1]]) @ T          # world image (frame-0 camera) -> this frame
        scale = math.sqrt(abs(np.linalg.det(Tf[:2, :2])))
        rot = math.degrees(math.atan2(Tf[1, 0], Tf[0, 0]))
        if k in cross_frames:
            order = rng.permutation(len(drones))
            for a_, b_ in zip(order[0::2], order[1::2]):
                A, B = drones[a_], drones[b_]
                if A.mode == "in" and B.mode == "in":
                    A.goal, B.goal = B.pos.copy(), A.pos.copy()
        mask = None
        fb = []
        scene = None
        if photo:      # depth map of this frame (shift gain, 0 = sky) in final output coordinates
            Sh = np.diag([0.5, 0.5, 1.0]) @ np.vstack([S, [0, 0, 1]]) @ np.diag([2.0, 2.0, 1.0])
            scene = cv2.warpAffine(bg.sh_out, Sh[:2], (bg.Wh, bg.Hh), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        if c["occlusion"] and not photo:
            m_new = sky_mask(frame)
            mask = m_new if mask_prev is None else 0.7 * mask_prev + 0.3 * m_new   # temporal smoothing
            mask_prev = mask
            if occl_z is None:
                occl_z = float(np.median([dd.zmax for dd in drones]) * 0.6)
        for b in birds:
            b.draw(frame, k)
        for d in sorted(drones, key=lambda dd: -dd.pos[2]):   # far first
            if d.mode == "in" and rng.random() < exit_p:
                d.start_exit()
            if d.pb and not d.pb_done and d.mode == "in" and k >= d.pb_frame and k % 5 == 0 and not d.plan:
                spot = find_hide_spot(cv2.resize(scene, (240, 135), interpolation=cv2.INTER_AREA), d.pos[2], rng, d.size_m)
                if spot:
                    Ti = np.linalg.inv(Tf)

                    def world(uv, zz):
                        q = Ti @ np.array([uv[0], max(uv[1], d.v_min), 1.0])
                        return np.array([(q[0] - CX) * zz / F_PX, (q[1] - CY) * zz / F_PX, zz])
                    zd = spot[2]
                    d.plan = [(world(spot[:2], zd), int(rng.uniform(0.5, 1.3) * fps))]
                    if spot[3]:
                        d.plan.append((world(spot[3], zd), 0))
                    d.zmax, d.logz_c, d.pb_done = max(d.zmax, zd * 1.05), math.log(zd), True
                elif k > 0.7 * n:
                    d.pb_done = True
            d.step(1.0 / fps, k)
            u, v, wpx = d.project()
            p = Tf @ np.array([u, v, 1.0])
            ux, vy = float(p[0]), float(p[1])
            vel = (ux - prev_px[d.id][0], vy - prev_px[d.id][1]) if d.id in prev_px else (0.0, 0.0)
            prev_px[d.id] = (ux, vy)
            wpx *= scale
            if not (-wpx * 2 < ux < W + wpx * 2 and -wpx * 2 < vy < H + wpx * 2):
                d.labelled = False
                d.hid_start = None
                continue
            occ = mask if (mask is not None and d.pos[2] > occl_z) else None
            box = render_drone(frame, assets.crop(d.meta), d.meta, ux, vy, wpx, d.base_rot + d.roll - rot, vel, d, c,
                               d.pos[2], occ, rng, scene=scene, lap_ref=getattr(bg, "lap_var", None))
            d.labelled = box is not None
            hs = getattr(d, "hid_start", None)
            if box is None and hs is None:
                d.hid_start = k + 1
            elif box is not None and hs is not None:
                if k - hs + 1 >= 8:
                    hid_events.append(dict(id=d.id, from_frame=hs, to_frame=k, pass_behind=d.pb))
                d.hid_start = None
            if box:
                gt_lines.append((k + 1, d.id, *box))
                fb.append((k + 1, d.id, *box))
        frame = weather_layer(frame, c["weather"], k, wstate, rng)
        enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, c["jpeg_quality"]])[1]
        frame = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        vw.write(frame)
        if job.get("yolo_every") and k % job["yolo_every"] == 0:
            stem = f"{name}_{k + 1:05d}"
            (yolo_dir / "images" / stem).with_suffix(".jpg").write_bytes(enc.tobytes())
            with open(yolo_dir / "labels" / f"{stem}.txt", "w") as fl:
                for (fr, tid, l, t, w, h) in fb:
                    fl.write(f"{job['yolo_class']} {(l + w / 2) / W:.6f} {(t + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        if k in preview_at:
            pv = frame.copy()
            for (fr, tid, l, t, w, h) in fb:
                cv2.rectangle(pv, (int(l), int(t)), (int(l + w), int(t + h)), (0, 0, 255), 2)
                cv2.putText(pv, str(tid), (int(l), int(t) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(out / "preview" / f"{k + 1:05d}.jpg"), cv2.resize(pv, (960, 540)))
        if job.get("preview_window"):
            if not preview_show(frame, fb, c, k):
                break
    vw.release()
    for d in drones:                      # runs still open at the end of the clip
        hs = getattr(d, "hid_start", None)
        if hs is not None and n - hs + 1 >= 8:
            hid_events.append(dict(id=d.id, from_frame=hs, to_frame=n, pass_behind=d.pb))
    c["hidden_runs"] = hid_events
    c["pass_behind_planned"] = int(sum(d.pb_done and not d.plan or bool(d.plan) for d in drones if d.pb))
    with open(out / "gt.txt", "w") as fg:
        for (fr, tid, l, t, w, h) in gt_lines:
            fg.write(f"{fr},{tid},{l:.1f},{t:.1f},{w:.1f},{h:.1f},1,1,1\n")
    widths = [g[4] for g in gt_lines]
    c.update(name=name, seed=job["seed"], n_frames=n, gt_rows=len(gt_lines),
             gt_width_median=round(float(np.median(widths)), 1) if widths else 0.0)
    json.dump(c, open(out / "conditions.json", "w"), indent=1)
    return c


class VideoOut:
    """H.264 via an ffmpeg pipe (fast, runs in its own process); falls back to OpenCV mp4v."""

    def __init__(self, path: Path, fps: int, use_ffmpeg: bool = True, crf: int = 20):
        import shutil
        import subprocess
        self.p = None
        if use_ffmpeg and shutil.which("ffmpeg"):
            self.p = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)), "-threads", "2",
                 "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    def write(self, frame: np.ndarray) -> None:
        if self.p:
            self.p.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.vw.write(frame)

    def release(self) -> None:
        if self.p:
            self.p.stdin.close()
            self.p.wait()
        else:
            self.vw.release()


_paused = {"on": False}


def preview_show(frame, boxes, c, k) -> bool:
    """OpenCV window. Keys: space = pause/resume, n = step one frame while paused, q/Esc = quit."""
    v = frame.copy()
    for (_, tid, l, t, w, h) in boxes:
        cv2.rectangle(v, (int(l), int(t)), (int(l + w), int(t + h)), (0, 0, 255), 2)
        cv2.putText(v, f"id {tid}", (int(l), int(t) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    txt = [f"frame {k + 1}", f"drones {c['n_drones']}  size~{c['size_px']:.0f}px  speed {c['speed_mps']:.1f}m/s",
           f"bg {c['background']}  bright {c['brightness']:.2f}  blur {c['motion_blur']:.2f}  shake {c['shake_px']:.1f}",
           f"jpeg {c['jpeg_quality']}  haze {c['haze_beta']:.3f}  occl {c['occlusion']}  camo {c['camouflage']:.2f}",
           f"weather {c['weather']}  birds {c['birds']}  lookalike {c['lookalike']}  crossing {c['crossing']}"]
    for i, s in enumerate(txt):
        cv2.putText(v, s, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imshow("synth preview (space pause, n step, q quit)", cv2.resize(v, (1280, 720)))
    while True:
        key = cv2.waitKey(0 if _paused["on"] else 33) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord(" "):
            _paused["on"] = not _paused["on"]
            if not _paused["on"]:
                return True
            continue
        if key == ord("n") or not _paused["on"]:
            return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="fara_like")
    p.add_argument("--clips", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--yolo-every", type=int, default=5, help="export every k-th frame to the YOLO dataset (0 = off)")
    p.add_argument("--yolo-class", type=int, default=0, help="class id in YOLO labels (fara's labelled set uses 0)")
    p.add_argument("--set", action="append", default=[], help="override a knob, e.g. --set n_drones=5")
    p.add_argument("--preview", action="store_true", help="show the first clip in an OpenCV window")
    a = p.parse_args()
    import sys
    import time
    valid = sorted(f.stem for f in PRESET_DIR.glob("*.yaml"))
    if not Path(a.preset).exists() and a.preset not in valid:
        sys.exit(f"Unknown preset '{a.preset}'. Valid presets: {', '.join(valid)}")
    ad = Path(a.assets)
    if not ad.is_dir() or not (ad / "crops.json").exists() or not any((ad / "crops").glob("*")):
        sys.exit(f"No assets found in '{a.assets}' (it is missing or empty).\n"
                 "Build them once first: double-click START_SYNTH.bat and choose 6, "
                 "or run python -m synth.prepare_assets (see synth/README.md).")
    preset = load_preset(a.preset)
    try:
        overrides = parse_overrides(a.set)
    except ValueError as e:
        sys.exit(f"Bad --set value: {e}")
    pre = Assets(a.assets)
    if pre.photos_skipped:
        print(f"photos skipped (too little sky): {', '.join(pre.photos_skipped)}", flush=True)
    print(f"stills: kept {len(pre.stills)} of {pre.n_stills_all}; photos: {len(pre.photos)}", flush=True)
    n_ok = sum(len(v) for v in pre.crops.values())
    print(f"cut-outs: kept {n_ok}, rejected {sum(pre.matte_rejected.values())} by the matte filter "
          f"{dict(sorted(pre.matte_rejected.items()))}", flush=True)
    out = Path(a.out)
    (out / "yolo" / "images").mkdir(parents=True, exist_ok=True)
    (out / "yolo" / "labels").mkdir(parents=True, exist_ok=True)
    pname = Path(a.preset).stem
    jobs = [dict(assets=a.assets, out=str(out), preset=preset, seed=a.seed * 100000 + i, name=f"{pname}_s{a.seed}_{i:04d}",
                 overrides=overrides, idx=i, run_seed=a.seed, yolo_every=a.yolo_every, yolo_class=a.yolo_class,
                 preview_window=a.preview and i == 0) for i in range(a.clips)]
    bgw = overrides.get("background", preset.get("background"))
    if (bgw == "scene" or (isinstance(bgw, dict) and bgw.get("scene", 0) > 0)) and pre.photos:
        # scene mode: each photo once per run, a share of the clips on photos with a pass-behind target
        from synth.compose_scene import plan_scene_photos
        cats = overrides.get("photo_category", preset.get("photo_category"))
        cats = [cats] if isinstance(cats, str) else (cats or [])
        plan = plan_scene_photos(pre, a.clips, a.seed, cats, float(preset.get("pass_behind_clip_share", 0.5)),
                                 preset.get("pass_behind_photos") or [])
        for j, (ph, fpb) in zip(jobs, plan):
            j["scene_photo"], j["scene_force_pb"] = ph, fpb
    t0 = time.time()
    res = []

    def done(r):
        res.append(r)
        print(f"clip {len(res)}/{len(jobs)} done, {r['n_frames']} frames, {r.get('n_drones', '?')} drones, "
              f"{time.time() - t0:.0f} s elapsed", flush=True)

    if a.preview or a.workers <= 1:
        for j in jobs:
            done(make_clip(j))
    else:
        with Pool(min(a.workers, len(jobs))) as pool:
            for r in pool.imap_unordered(make_clip, jobs):
                done(r)
    dt = time.time() - t0
    frames = sum(r["n_frames"] for r in res)
    (out / "yolo" / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}/yolo\ntrain: images\nval: images\nnames:\n  {a.yolo_class}: drone\n")
    print(f"{len(res)} clips, {frames} frames in {dt:.1f} s wall = {dt / max(frames, 1) * 1000:.1f} ms/frame "
          f"({a.workers} workers)")
    print(f"Done. Output: {out.resolve()}\n"
          f"  clips: {out.resolve() / 'clips'}  (open a clip's preview/ folder to look at labelled frames)\n"
          f"  next: python -m synth.check_labels \"{out}\"")


if __name__ == "__main__":
    main()
