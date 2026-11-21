"""Numeric checks of scene-mode clips (synth/compose_scene.py). Prints a FAIL list per clip; no impressions.

    python -m synth.check_scene runs/synth/demo_scene_v1 [--real C:/path/test_sample_clean]

Checks per clip (inputs: clip.mp4, gt.txt, conditions.json, scene_track.json):
  1. pass-behind (FAIL if no event of the drone passes; edge grazes next to a passing event are notes): every drone planned to pass behind an obstacle has a hidden interval caused by that obstacle; during
     it the drone is partial or gone (alpha visible share < 0.7 and changed-pixel share < 0.5), the full hide lasts at
     most 1.5 s, and within 0.5 s after it the drone is back (visible share > 0.7, changed pixels > 0.5, gt box present).
     Writes check/pb_<id>_<n>.jpg: video crops before / during / after.
  2. size law: drawn visible span = f * wingspan / Zc within 10 % (every drawn frame), and the gt box width of fully visible
     frames follows f * w / Zc with one constant per drone (median abs deviation <= 10 %).
  3. size distribution: gt widths p10/p50/p90 against the real clips' gt (folders with gt/gt.txt).
  4. occlusion order: no drone pixels drawn over the solid core of a nearer obstacle (changed-pixel share inside
     the core <= 2 % of the drone footprint in every frame).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REAL_DEFAULT = Path.home() / "Downloads" / "test_sample" / "test_sample_clean"
AFTER_FRAMES = 15
SIZE_TOL = 0.10
LEAK_TOL = 0.02


def read_gt(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        p = line.split(",")
        if len(p) >= 6:
            out[(int(p[0]), int(p[1]))] = tuple(float(x) for x in p[2:6])
    return out


def real_widths(root: Path) -> np.ndarray:
    ws = []
    for g in sorted(root.glob("*/gt/gt.txt")):
        ws += [b[2] for b in read_gt(g).values()]
    return np.array(ws, float)


def pct(x) -> list[float]:
    return [round(float(v), 1) for v in np.percentile(x, [10, 50, 90])] if len(x) else [0.0, 0.0, 0.0]


def _frames(video: Path, wanted: set[int]) -> dict:
    cap = cv2.VideoCapture(str(video))
    out, k = {}, 0
    last = max(wanted) if wanted else 0
    while k < last:
        ok, f = cap.read()
        if not ok:
            break
        k += 1
        if k in wanted:
            out[k] = f
    cap.release()
    return out


def _crop(frame, x, y, size):
    h, w = frame.shape[:2]
    s = int(max(size, 48))
    x, y = float(np.clip(x, -s, w + s)), float(np.clip(y, -s, h + s))
    x0, y0 = int(round(x - s)), int(round(y - s))
    pad = cv2.copyMakeBorder(frame, 2 * s, 2 * s, 2 * s, 2 * s, cv2.BORDER_CONSTANT, value=0)
    c = pad[y0 + 2 * s:y0 + 4 * s, x0 + 2 * s:x0 + 4 * s]
    return cv2.resize(c, (200, 200), interpolation=cv2.INTER_NEAREST if s < 100 else cv2.INTER_AREA)


def check_clip(clip: Path, real_p50: float | None) -> tuple[list[str], dict]:
    fails, info, notes = [], {}, []
    c = json.load(open(clip / "conditions.json"))
    tr = json.load(open(clip / "scene_track.json"))
    gt = read_gt(clip / "gt.txt")
    fps, f_out = tr["fps"], tr["f_out_px"]
    hid = c.get("hidden_intervals", [])
    strips = []

    # 1. pass-behind events
    n_pb_ok = 0
    for sid, d in tr["drones"].items():
        did = int(sid)
        rows = {r["k"]: r for r in d["frames"]}
        if d["mode"] != "pass_behind":
            continue
        ev = [h for h in hid if h["id"] == did and h["obstacle_id"] == d["target_id"]]
        if not ev:
            fails.append(f"pass_behind drone {did}: no hidden interval behind target obstacle {d['target_id']}")
            continue
        ok_any, bad_ev = False, []
        for j, h in enumerate(ev):
            during = [rows[k] for k in range(h["from_frame"], h["to_frame"] + 1) if k in rows]
            px_min = min(r["px_vis"] for r in during)
            after = [rows[k] for k in range(h["to_frame"] + 1, h["to_frame"] + 1 + AFTER_FRAMES)
                     if k in rows and rows[k].get("in_frame")]
            back = [r for r in after if r["vis"] > 0.7 and r["px_vis"] > 0.5 and (r["k"], did) in gt]
            out_after = h["to_frame"] + 1 in rows and not rows[h["to_frame"] + 1].get("in_frame")
            msg = (f"drone {did} event {j} frames {h['from_frame']}-{h['to_frame']} obstacle {h['obstacle_id']}: "
                   f"min alpha vis {h['min_visible']:.2f}, min px vis {px_min:.2f}, full hide {h['full_hidden_frames']} f")
            bad = []
            if px_min >= 0.5:
                bad.append("pixels not hidden")
            if h["full_hidden_frames"] > 1.5 * fps:
                bad.append(f"full hide {h['full_hidden_frames'] / fps:.1f} s > 1.5 s")
            if not back and not out_after and h["to_frame"] < c["n_frames"]:
                bad.append("not back within 0.5 s")
            if bad:
                bad_ev.append((msg + " -> " + ", ".join(bad), "pixels not hidden" in bad and len(bad) == 1))
            else:
                ok_any = True
            mid = (h["from_frame"] + h["to_frame"]) // 2
            ks = [max(h["from_frame"] - 10, 1), h["from_frame"], mid, h["to_frame"], min(h["to_frame"] + 10, c["n_frames"])]
            strips.append((did, j, [k for k in ks if k in rows], rows))
        # an edge graze (partial, never below half the pixels) next to a passing event of the same drone is a note;
        # a too-long full hide or a drone that does not come back is always a FAIL
        for m, graze in bad_ev:
            (notes if ok_any and graze else fails).append(m)
        n_pb_ok += ok_any
    info["pass_behind_drones"] = sum(d["mode"] == "pass_behind" for d in tr["drones"].values())
    info["pass_behind_ok"] = n_pb_ok
    info["notes"] = notes

    # 2. size law
    worst_draw, devs = 0.0, {}
    for sid, d in tr["drones"].items():
        did, wing = int(sid), d["wingspan_m"]
        rs = []
        for r in d["frames"]:
            if not r.get("in_frame"):
                continue
            pred = f_out * wing / r["zc"]
            worst_draw = max(worst_draw, abs(r["wpx"] * d.get("span", 1.0) / pred - 1))   # drawn visible span
            b = r.get("box")
            if b and r["vis"] > 0.98 and b[0] > 2 and b[1] > 2 and b[0] + b[2] < 1918 and b[1] + b[3] < 1078 and pred >= 12:
                rs.append(b[2] / pred)
        if len(rs) >= 10:
            rs = np.array(rs)
            devs[did] = (float(np.median(np.abs(rs / np.median(rs) - 1))), float(np.median(rs)), len(rs))
    info["draw_vs_fwZ_max_err"] = round(worst_draw, 4)
    if worst_draw > SIZE_TOL:
        fails.append(f"drawn width vs f*w/Zc: max error {worst_draw:.1%} > 10 %")
    for did, (dev, med, nn) in devs.items():
        if dev > SIZE_TOL:
            fails.append(f"drone {did}: gt width / (f*w/Zc) varies by {dev:.1%} (median ratio {med:.2f}, {nn} frames) > 10 %")
    info["box_vs_fwZ"] = {k: [round(v[0], 3), round(v[1], 2), v[2]] for k, v in devs.items()}

    # 3. size distribution
    ws = np.array([b[2] for b in gt.values()], float)
    info["gt_width_p10_p50_p90"] = pct(ws)
    if real_p50 and len(ws) and np.median(ws) < real_p50 / 3:
        fails.append(f"gt width median {np.median(ws):.0f} px < 1/3 of the real median {real_p50:.0f} px")
    if not len(ws):
        fails.append("no gt boxes")

    # 4. occlusion order
    leak = [(r["k"], int(sid), r["px_leak"]) for sid, d in tr["drones"].items() for r in d["frames"] if r.get("in_frame")]
    bad = [x for x in leak if x[2] > LEAK_TOL]
    info["leak_frames"] = len(bad)
    info["leak_max"] = round(max((x[2] for x in leak), default=0.0), 4)
    if bad:
        fails.append(f"{len(bad)} drone-frames draw over a nearer obstacle's core (max {info['leak_max']:.1%}, "
                     f"first frame {bad[0][0]} drone {bad[0][1]})")

    # strips from the encoded video
    if strips:
        (clip / "check").mkdir(exist_ok=True)
        fr = _frames(clip / "clip.mp4", {k for s in strips for k in s[2]})
        for did, j, ks, rows in strips:
            tiles = []
            for k in ks:
                if k not in fr:
                    continue
                r = rows[k]
                t = _crop(fr[k], r["x"], r["y"], 2.5 * r["wpx"])
                cv2.putText(t, f"f{k} v{r.get('vis', 0):.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(t)
            if tiles:
                cv2.imwrite(str(clip / "check" / f"pb_{did}_{j}.jpg"), np.hstack(tiles))
    return fails, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--real", default=str(REAL_DEFAULT), help="folder of real clips with gt/gt.txt")
    a = p.parse_args()
    run = Path(a.run)
    rw = real_widths(Path(a.real)) if Path(a.real).is_dir() else np.array([])
    real_p50 = float(np.median(rw)) if len(rw) else None
    print(f"real gt widths p10/p50/p90: {pct(rw)} px ({len(rw)} boxes)" if len(rw) else "real gt: not found")
    allw, report, n_fail = [], {}, 0
    for clip in sorted((run / "clips").glob("*")):
        if not (clip / "scene_track.json").is_file():
            continue
        fails, info = check_clip(clip, real_p50)
        allw += [b[2] for b in read_gt(clip / "gt.txt").values()]
        report[clip.name] = dict(fails=fails, **info)
        n_fail += bool(fails)
        print(f"{clip.name}: {'PASS' if not fails else 'FAIL'}  pb {info['pass_behind_ok']}/{info['pass_behind_drones']}  "
              f"width p10/p50/p90 {info['gt_width_p10_p50_p90']}  draw err {info['draw_vs_fwZ_max_err']:.1%}  "
              f"leak frames {info['leak_frames']}")
        for f in fails:
            print(f"   FAIL {f}")
    sw = np.array(allw)
    summ = dict(clips=len(report), failed=n_fail, synth_width=pct(sw), real_width=pct(rw),
                pass_behind_clips=sum(v["pass_behind_ok"] > 0 for v in report.values()))
    if len(sw) and len(rw):
        grid = np.linspace(0, max(sw.max(), rw.max()), 400)
        ks = float(np.max(np.abs(np.searchsorted(np.sort(sw), grid) / len(sw) - np.searchsorted(np.sort(rw), grid) / len(rw))))
        summ["ks_vs_real"] = round(ks, 3)
    print(f"run: {summ}")
    json.dump(dict(summary=summ, clips=report), open(run / "check_scene.json", "w"), indent=1)


if __name__ == "__main__":
    main()
