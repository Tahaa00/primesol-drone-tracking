"""Re-entry edge-evidence study: replay exact detection caches and gt-based simulations per TrackerConfig.

python scripts/study_reentry_edge.py <repo> <practice-root> <cache-dir> <out-dir> [configs.json]

Per config: cache replay (pooled IDF1/MOTA/ID switches/IDs, Case 2 same-ID returns) and simulations
(perfect gt boxes + 8 noisy seeds from bench_idlayer_gt.DetectorNoise: mean pooled IDF1, switches, same-ID).
"""
import json
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

repo, practice, cache_dir, out = (Path(a) for a in sys.argv[1:5])  # optional 5th: configs JSON
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
from primesol.evaluation import discover_videos, load_mot, mot_accumulator, score_sequences  # noqa: E402
from primesol.skytrack import SkyTracker, TrackerConfig  # noqa: E402
from eval_idlayer import replay_cache  # noqa: E402
from case2.case2_events import find_reentries, match_frames, score_reentries  # noqa: E402
from bench_idlayer_gt import DetectorNoise, gt_boxes  # noqa: E402

IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])
SEQS = [(n, gt) for n, _, gt in discover_videos(practice) if gt is not None]
FRAMES = {n: len(np.unique(np.loadtxt(gt, delimiter=",")[:, 0])) for n, gt in SEQS}
NFR = {"final_test_sample_2_PXL_20261113_155046638_easy": 511,
       "final_test_sample_PXL_20261113_155046638_medium": 713,
       "test_6_hard_PXL_20261113_154422245_hard": 1375}
TRUTH = {n: load_mot(gt) for n, gt in SEQS}
EVENTS = {n: find_reentries(TRUTH[n], 15, 30, 60) for n in TRUTH}

CONFIGS = json.loads((repo / "configs" / "reentry_edge_study.json").read_text())


if len(sys.argv) > 5:
    CONFIGS = json.loads(Path(sys.argv[5]).read_text())


def score_dir(directory, names):
    accs = [mot_accumulator(dict(SEQS)[n], directory / f"{n}.txt") for n in names]
    standard = score_sequences(accs, names)
    same = total = 0
    per = {}
    for n in names:
        res = score_reentries(EVENTS[n], match_frames(TRUTH[n], load_mot(directory / f"{n}.txt"), 0.5))
        s = sum(e["outcome"] == "same_id" for e in res)
        per[n] = (s, len(res))
        same += s
        total += len(res)
    ids = sum(len({l.split(",")[1] for l in (directory / f"{n}.txt").read_text().splitlines()}) for n in names)
    return standard, same, total, ids, per


def run_sim(cfg_kwargs, directory, seed):
    directory.mkdir(parents=True, exist_ok=True)
    for n, gt in SEQS:
        boxes = gt_boxes(gt)
        args = Namespace(noise_seed=seed, miss=.15, burst_rate=.01, jitter=.05, fp_rate=.1)
        noise = DetectorNoise(args, n, 1920, 1080) if seed is not None else None
        trk = SkyTracker(30.0, 1920, 1080, TrackerConfig(**cfg_kwargs))
        lines = []
        for f in range(1, NFR[n] + 1):
            fb = boxes.get(f, [])
            dets = noise(fb) if noise else [(*b[1:], .9) for b in fb]
            for t in trk.step(np.array(dets, dtype=float).reshape(-1, 5), IDENTITY, False):
                line = t.to_mot(img_w=1920, img_h=1080)
                if line:
                    lines.append(line)
        (directory / f"{n}.txt").write_text("\n".join(lines) + "\n")


rows = {}
names = [n for n, _ in SEQS]
for name, kw in CONFIGS.items():
    real = out / name / "real"
    real.mkdir(parents=True, exist_ok=True)
    for n in names:
        replay_cache(cache_dir / f"{n}.npz", real / f"{n}.txt", TrackerConfig(**kw))
    st, same, total, ids, per = score_dir(real, names)
    o = st["OVERALL"]
    sim_idf1, sim_sw, sim_same, sim_total = [], 0, 0, 0
    for seed in [None, *range(8)]:
        d = out / name / f"sim_{'perfect' if seed is None else seed}"
        run_sim(kw, d, seed)
        s2, sm, tt, _, _ = score_dir(d, names)
        sim_idf1.append(s2["OVERALL"]["idf1"])
        sim_sw += int(s2["OVERALL"]["num_switches"])
        sim_same += sm
        sim_total += tt
    rows[name] = {"config": kw, "real": {"idf1": o["idf1"], "mota": o["mota"], "idsw": int(o["num_switches"]), "ids": ids,
                                         "same_id": same, "returns": total,
                                         "per_video_idf1": {k.rsplit('_', 1)[-1]: st[k]["idf1"] for k in names},
                                         "per_video_same": {k.rsplit('_', 1)[-1]: per[k] for k in names}},
                  "sim": {"mean_idf1": float(np.mean(sim_idf1)), "perfect_idf1": sim_idf1[0], "idsw_total": sim_sw,
                          "same_id": sim_same, "returns": sim_total}}
    r, s = rows[name]["real"], rows[name]["sim"]
    print(f"{name:18s} REAL IDF1 {r['idf1']:.4f} MOTA {r['mota']:.4f} IDSW {r['idsw']:2d} IDs {r['ids']:2d} same-ID {r['same_id']}/{r['returns']} "
          f"[e/m/h IDF1 {'/'.join(f'{v:.3f}' for v in r['per_video_idf1'].values())}] | "
          f"SIM mean IDF1 {s['mean_idf1']:.4f} (perfect {s['perfect_idf1']:.3f}) IDSW {s['idsw_total']} same-ID {s['same_id']}/{s['returns']}", flush=True)
(out / "study.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
