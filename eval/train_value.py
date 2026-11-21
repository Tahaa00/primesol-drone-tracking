"""Does synthetic data help the detector? One command, several training arms, same budget each.

    python -m eval.train_value --real-images REAL_IMG_DIR --real-prefix fara_ easy_ \
        --pool v6=SYNTH_RUN_A,SYNTH_RUN_B --pool foldB=SYNTH_RUN_C --pool-leaks v6=hard foldB=medium \
        --eval-clip hard=HARD_CLIP_DIR --eval-clip medium=MEDIUM_CLIP_DIR \
        --model yolo26n.pt --epochs 3 --imgsz 960 --out runs/train_value [--hard-neg] [--no-pretrain]

Arms (each trained from --model with the same epochs / imgsz / batch / seed):
  real                    real images only (baseline)
  mix_<pool>_<r>          real + r * len(real) synthetic frames from the pool (r from --ratios)
  pre_<pool>              pretrain on the pool for --epochs, then fine-tune on real for --epochs
  neg_<pool>              (--hard-neg) real + synthetic hard negatives: frames with no drone, or from
                          clips with birds / look-alike objects, --neg-ratio * len(real) frames
Each arm is scored on every --eval-clip with eval/run_pipeline.py (detector -> tracker -> F1, precision,
recall, IDF1, recovery). The last epoch's weights are used (no checkpoint picked on a test clip).
A cell is marked `*` when the pool's assets (drone cut-outs / backgrounds) came from that eval clip
(--pool-leaks), so that number is not a fair test. Arms with metrics already on disk are skipped, so the
command can be re-run with an extra --pool to add arms.
Outputs: OUT/results.csv, OUT/results.md, OUT/<arm>/eval/*_metrics.json, OUT/train/<arm>/weights/last.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

METRICS = ("f1", "precision", "recall", "idf1", "recovery_rate")


def real_images(dirs, prefixes):
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.jpg")):
            if not prefixes or p.name.startswith(tuple(prefixes)):
                out.append(str(p.resolve()))
    return out


def pool_images(run_dirs):
    out = []
    for r in run_dirs:
        out += [str(x.resolve()) for x in sorted((Path(r) / "yolo" / "images").glob("*.jpg"))]
    return out


def label_of(img):
    p = Path(img)
    return p.parent.parent / "labels" / (p.stem + ".txt")


def hard_negatives(run_dirs):
    """Synthetic frames with no drone label, plus every frame of clips with birds or look-alikes."""
    tricky = set()
    for r in run_dirs:
        for c in (Path(r) / "clips").glob("*/conditions.json"):
            d = json.loads(c.read_text())
            if (d.get("birds") or 0) > 0 or d.get("lookalike"):
                tricky.add(c.parent.name)
    out = []
    for img in pool_images(run_dirs):
        lab = label_of(img)
        clip = Path(img).stem.rsplit("_", 1)[0]
        if clip in tricky or not lab.exists() or lab.stat().st_size == 0:
            out.append(img)
    return out


def sample(lst, n, seed):
    lst = list(lst)
    random.Random(seed).shuffle(lst)
    return lst[:n]


def write_set(d, name, train, val):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.txt").write_text("\n".join(train) + "\n")
    (d / "val.txt").write_text("\n".join(val) + "\n")
    y = d / f"{name}.yaml"
    y.write_text(f"path: {d.resolve().as_posix()}\ntrain: {name}.txt\nval: val.txt\nnames:\n  0: drone\n")
    return y


def train(model, data, name, a):
    import torch
    from ultralytics import YOLO

    t0 = time.time()
    YOLO(model).train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed,
                      deterministic=True, workers=a.workers, device=a.device, val=False, plots=False,
                      project=str(Path(a.out).resolve() / "train"), name=name, exist_ok=True, verbose=False)
    torch.cuda.empty_cache()
    w = Path(a.out).resolve() / "train" / name / "weights" / "last.pt"
    print(f"[train] {name} done in {time.time() - t0:.0f}s -> {w}", flush=True)
    return w, time.time() - t0


def evaluate(weights, arm_dir, a):
    from eval.run_pipeline import main as run

    ev = arm_dir / "eval"
    args = ["--weights", str(weights), "--out", str(ev), "--imgsz", str(a.imgsz), "--conf", str(a.conf),
            "--max-drones", str(a.max_drones), "--every", str(a.every), "--device", str(a.device)]
    for _, c in a.eval_clips:
        args += ["--clip", c]
    run(args)
    res = {}
    for tag, c in a.eval_clips:
        m = json.loads((ev / f"{Path(c).name}_metrics.json").read_text())
        res[tag] = {k: m.get(k) for k in METRICS}
    return res


def plan_arms(a, real):
    """-> list of (arm, stages) where stages = [(set_name, image_list), ...] trained in order."""
    arms = [("real", [("real", real)])]
    n = len(real)
    for pname, runs in a.pools:
        pool = pool_images(runs)
        if not pool:
            print(f"[plan] pool {pname}: no images, skipped")
            continue
        for r in a.ratios:
            k = min(int(n * r), len(pool))
            tag = f"mix_{pname}_{r:g}"
            if k < int(n * r):
                print(f"[plan] {tag}: pool has only {len(pool)} frames, using {k} (ratio {k / n:.2f})")
            arms.append((tag, [(tag, real + sample(pool, k, a.seed))]))
        if a.pretrain:
            arms.append((f"pre_{pname}", [(f"pre_{pname}_synth", sample(pool, min(len(pool), n), a.seed)),
                                           (f"pre_{pname}_real", real)]))
        if a.hard_neg:
            neg = hard_negatives(runs)
            k = min(int(n * a.neg_ratio), len(neg))
            print(f"[plan] neg_{pname}: {len(neg)} hard-negative frames, using {k}")
            arms.append((f"neg_{pname}", [(f"neg_{pname}", real + sample(neg, k, a.seed))]))
    return arms


def write_tables(rows, a):
    out = Path(a.out)
    tags = [t for t, _ in a.eval_clips]
    head = ["arm", "train_images", "synth_images", "train_s"] + [f"{t}_{m}" for t in tags for m in METRICS]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head + ["leaky_clips"])
        for r in rows:
            w.writerow([r["arm"], r["train_images"], r["synth_images"], f"{r['train_s']:.0f}"]
                       + [r["eval"][t][m] for t in tags for m in METRICS] + [" ".join(r["leaks"])])

    def fmt(v):
        return "-" if v is None else f"{v:.3f}"

    md = [f"epochs {a.epochs}, imgsz {a.imgsz}, batch {a.batch}, seed {a.seed}, model {Path(a.model).name}, "
          f"conf {a.conf}, max-drones {a.max_drones}, last-epoch weights. `*` = pool assets came from that clip.",
          "", "| arm | train imgs (synth) | " + " | ".join(f"{t} F1 / P / R / IDF1 / recov" for t in tags) + " |",
          "|---|---|" + "---|" * len(tags)]
    for r in rows:
        cells = []
        for t in tags:
            e = r["eval"][t]
            cells.append(" / ".join(fmt(e[m]) for m in METRICS) + (" *" if t in r["leaks"] else ""))
        md.append(f"| {r['arm']} | {r['train_images']} ({r['synth_images']}) | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def kv(s):
    k, v = s.split("=", 1)
    return k, v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-images", nargs="+", required=True, help="dirs of real YOLO images (labels in ../labels)")
    ap.add_argument("--real-prefix", nargs="*", default=[], help="only file names with these prefixes")
    ap.add_argument("--pool", action="append", default=[], type=kv, help="NAME=SYNTH_RUN[,SYNTH_RUN...]")
    ap.add_argument("--pool-leaks", nargs="*", default=[], type=kv, help="NAME=EVALTAG[,EVALTAG]")
    ap.add_argument("--eval-clip", action="append", required=True, type=kv, help="TAG=CLIP_DIR")
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.3, 1.0])
    ap.add_argument("--no-pretrain", dest="pretrain", action="store_false")
    ap.add_argument("--hard-neg", action="store_true")
    ap.add_argument("--neg-ratio", type=float, default=0.1)
    ap.add_argument("--only", nargs="*", default=None, help="run only these arm names")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-drones", default="2")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.pools = [(k, v.split(",")) for k, v in a.pool]
    a.eval_clips = a.eval_clip
    leaks = {k: v.split(",") for k, v in a.pool_leaks}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    real = real_images(a.real_images, a.real_prefix)
    if not real:
        raise SystemExit("no real images found")
    val = real[:16]  # Ultralytics needs a val set; per-epoch val is off (val=False)
    arms = plan_arms(a, real)
    if a.only:
        arms = [x for x in arms if x[0] in a.only]
    print(f"[plan] real {len(real)}; arms: {[x[0] for x in arms]}", flush=True)
    rows = []
    for arm, stages in arms:
        arm_dir = out / arm
        done = arm_dir / "result.json"
        if done.exists():
            rows.append(json.loads(done.read_text()))
            print(f"[skip] {arm} (result on disk)")
            continue
        weights, secs = a.model, 0.0
        for set_name, imgs in stages:
            y = write_set(out / "data" / set_name, set_name, imgs, val)
            weights, s = train(weights, y, set_name, a)
            secs += s
        pool = arm.split("_")[1] if "_" in arm else None
        n_syn = len(stages[-1][1]) - len(real) if len(stages) == 1 else len(stages[0][1])
        row = {"arm": arm, "train_images": sum(len(s[1]) for s in stages), "synth_images": n_syn,
               "train_s": secs, "weights": str(weights), "leaks": leaks.get(pool, []) if pool else [],
               "eval": evaluate(weights, arm_dir, a)}
        arm_dir.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(row, indent=2))
        rows.append(row)
        write_tables(rows, a)
    write_tables(rows, a)


if __name__ == "__main__":
    main()
