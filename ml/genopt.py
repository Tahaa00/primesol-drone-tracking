"""Optuna TPE search over the realism knobs of the 2D generator (docs/ml-generator-loop.md 3.3).

    python -m ml.genopt --assets ASSETS --real-clips real/tune_a real/tune_b --out runs/genopt --trials 40 \
        [--full-check-every 10 --real-images IMGDIR --eval-clip CLIPDIR]

Trial: sample knobs (configs/genopt_space.yaml) -> generate a small batch -> eval.proxy vs real tune clips.
value = auroc + lam * size_ks (lower is better; KID is logged as a user attribute). Study lives in
OUT/study.db (SQLite), so a Colab restart resumes it. Writes OUT/best_params.yaml and OUT/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_SPACE = ROOT / "configs" / "genopt_space.yaml"


def load_space(path=DEFAULT_SPACE) -> dict:
    space = yaml.safe_load(Path(path).read_text())
    for name, spec in space["knobs"].items():
        t = spec.get("type")
        if t in ("float", "int", "range"):
            if not spec["low"] <= spec["high"]:
                raise ValueError(f"{name}: low > high")
        elif t == "categorical":
            if not spec.get("choices"):
                raise ValueError(f"{name}: categorical needs choices")
        else:
            raise ValueError(f"{name}: unknown type {t!r}")
    return space


def suggest(trial, space: dict) -> dict:
    """Sample one value per knob -> {generator knob: value} ready for --set."""
    params = {}
    for name, s in space["knobs"].items():
        t, log = s["type"], bool(s.get("log"))
        if t == "float":
            v = trial.suggest_float(name, s["low"], s["high"], log=log)
            if s.get("as") == "tone_dark":
                params["tone"] = {"dark": round(v, 4), "light": round(1 - v, 4)}
                continue
            params[name] = round(v, 4)
        elif t == "int":
            params[name] = trial.suggest_int(name, int(s["low"]), int(s["high"]), log=log)
        elif t == "categorical":
            params[name] = trial.suggest_categorical(name, s["choices"])
        else:  # range: two params, kept ordered
            a = trial.suggest_float(f"{name}_lo", s["low"], s["high"], log=log)
            b = trial.suggest_float(f"{name}_hi", s["low"], s["high"], log=log)
            params[name] = [round(min(a, b), 3), round(max(a, b), 3)]
    return params


def set_args(params: dict) -> list[str]:
    out = []
    for k, v in params.items():
        out += ["--set", f"{k}={json.dumps(v) if isinstance(v, (list, dict)) else v}"]
    return out


def subprocess_generator(assets: str, preset: str = "fara_like", workers: int = 4):
    """Default generator: python -m synth.generate ... Returns generator(params, out_dir, seed, n_clips) -> out_dir."""
    def gen(params, out_dir, seed, n_clips):
        cmd = [sys.executable, "-m", "synth.generate", "--assets", str(assets), "--preset", preset,
               "--clips", str(n_clips), "--seed", str(seed), "--workers", str(workers), "--out", str(out_dir),
               *set_args(params)]
        subprocess.run(cmd, check=True, cwd=ROOT)
        return Path(out_dir)
    return gen


def synth_clip_dirs(root) -> list[Path]:
    return [d for d in sorted((Path(root) / "clips").glob("*")) if (d / "clip.mp4").exists() and (d / "gt.txt").exists()]


def subprocess_full_check(real_images: list[str], eval_clip: str, real_prefix=None, epochs: int = 3,
                          ratio: float = 0.05, extra: list[str] | None = None):
    """Default full check: eval/train_value.py with real + `ratio` synthetic, F1 on the real eval clip.
    Returns full_check(synth_root, work_dir) -> {"f1": ..., ...}."""
    def check(synth_root, work_dir):
        arm = f"mix_trial_{ratio:g}"
        cmd = [sys.executable, "-m", "eval.train_value", "--real-images", *real_images]
        if real_prefix:
            cmd += ["--real-prefix", *real_prefix]
        cmd += ["--pool", f"trial={synth_root}", "--ratios", str(ratio), "--no-pretrain", "--only", arm,
                "--eval-clip", f"tune={eval_clip}", "--epochs", str(epochs), "--out", str(work_dir), *(extra or [])]
        subprocess.run(cmd, check=True, cwd=ROOT)
        row = json.loads((Path(work_dir) / arm / "result.json").read_text())
        return dict(row["eval"]["tune"])
    return check


def make_objective(space, generator, proxy_fn, real_dirs, out_dir, n_clips=6, n_crops=600, lam=0.5,
                   full_check=None, full_check_every=0, base_seed=0):
    """Optuna objective. generator(params, out_dir, seed, n_clips); proxy_fn(real_dirs, synth_dirs, n_crops, seed)."""
    out_dir = Path(out_dir)

    def objective(trial):
        params = suggest(trial, space)
        tdir = out_dir / "trials" / f"{trial.number:04d}"
        seed = base_seed + trial.number
        t0 = time.time()
        root = generator(params, tdir, seed, n_clips)
        m = proxy_fn(real_dirs, synth_clip_dirs(root), n_crops, seed)
        auroc, ks = m["auroc"], m["size_ks"]
        if auroc != auroc or ks != ks:  # NaN: too few crops
            import optuna
            print(f"trial {trial.number}: proxy returned NaN ({m}); pruned")
            raise optuna.TrialPruned(f"proxy NaN: {m}")
        trial.set_user_attr("params", params)
        trial.set_user_attr("auroc", auroc)
        trial.set_user_attr("size_ks", ks)
        trial.set_user_attr("kid", m.get("kid"))
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        if full_check and full_check_every > 0 and (trial.number + 1) % full_check_every == 0:
            real = full_check(root, tdir / "full_check")
            trial.set_user_attr("real_f1", real.get("f1"))
            trial.set_user_attr("real", real)
        return auroc + lam * ks

    return objective


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def spearman(study) -> float | None:
    """Rank correlation of proxy value vs real F1 over trials that had a full check (plan: trust proxy if |rho| >= 0.7 over ~20 full checks)."""
    pts = [(t.value, t.user_attrs["real_f1"]) for t in study.trials
           if t.value is not None and t.user_attrs.get("real_f1") is not None]
    if len(pts) < 3:
        return None
    from scipy import stats
    rho = stats.spearmanr([p[0] for p in pts], [p[1] for p in pts]).statistic
    return None if rho != rho else float(rho)


def write_results(study, out_dir, hardware="cpu", seconds=0.0) -> dict:
    out_dir = Path(out_dir)
    try:
        best = study.best_trial
    except ValueError:
        raise SystemExit("genopt: no trial completed (all pruned/failed); nothing to write") from None
    params = best.user_attrs["params"]
    (out_dir / "best_params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metrics = {"proxy": {"auroc": best.user_attrs["auroc"], "kid": best.user_attrs.get("kid"),
                         "size_ks": best.user_attrs["size_ks"]},
               "hardware": hardware, "seconds": round(seconds, 1), "git_sha": git_sha(),
               "best_trial": best.number, "value": best.value, "n_trials": len(study.trials),
               "proxy_vs_real_f1_spearman": spearman(study)}
    if best.user_attrs.get("real"):
        metrics["real"] = best.user_attrs["real"]
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run_study(space, generator, proxy_fn, real_dirs, out_dir, trials=20, n_clips=6, n_crops=600, lam=0.5,
              full_check=None, full_check_every=0, seed=0, hardware="cpu") -> dict:
    import optuna

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name="genopt", storage=f"sqlite:///{(out_dir / 'study.db').as_posix()}",
                                direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed))
    todo = max(trials - len([t for t in study.trials if t.state.is_finished()]), 0)  # resumable: --trials is the total
    t0 = time.time()
    obj = make_objective(space, generator, proxy_fn, real_dirs, out_dir, n_clips, n_crops, lam, full_check,
                         full_check_every, seed)
    if todo:
        study.optimize(obj, n_trials=todo)
    return write_results(study, out_dir, hardware, time.time() - t0)


def _find_split(clip: Path, bench_root=None):
    if bench_root:
        f = Path(bench_root) / "split.json"
        return (Path(bench_root), f) if f.exists() else (None, None)
    for p in clip.resolve().parents:
        if (p / "split.json").exists():
            return p, p / "split.json"
    return None, None


def guard_holdout(clips, bench_root=None) -> None:
    """Refuse clips listed under `holdout` in an eval/real_bench split.json (tuning must not see the holdout)."""
    bad = []
    for c in clips:
        root, f = _find_split(Path(c), bench_root)
        if not f:
            continue
        hold = set(json.loads(f.read_text()).get("holdout", []))
        try:
            rel = Path(c).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
        if rel in hold:
            bad.append(str(c))
    if bad:
        raise SystemExit(f"genopt: refusing holdout clips (listed in split.json): {', '.join(bad)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", required=True, help="asset dir for synth.generate")
    ap.add_argument("--real-clips", nargs="+", required=True, help="real tune clip dirs (video.mp4 + gt/gt.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--space", default=str(DEFAULT_SPACE))
    ap.add_argument("--preset", default=None, help="base preset (default: base_preset of the space file)")
    ap.add_argument("--trials", type=int, default=30, help="total trials in the study (resumes an existing DB)")
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--n-crops", type=int, default=600)
    ap.add_argument("--lam", type=float, default=0.5, help="weight of the size KS distance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hardware", default="cpu")
    ap.add_argument("--full-check-every", type=int, default=0, help="every K-th trial run eval/train_value.py (0 = off)")
    ap.add_argument("--real-images", nargs="*", default=[], help="real YOLO image dirs for the full check")
    ap.add_argument("--real-prefix", nargs="*", default=[])
    ap.add_argument("--eval-clip", default=None, help="real clip dir scored in the full check")
    ap.add_argument("--bench-root", default=None, help="real_bench root with split.json (default: found above each clip)")
    ap.add_argument("--full-epochs", type=int, default=3)
    a = ap.parse_args(argv)
    guard_holdout(a.real_clips + ([a.eval_clip] if a.eval_clip else []), a.bench_root)

    from eval import proxy
    space = load_space(a.space)
    full = None
    if a.full_check_every > 0:
        if not (a.real_images and a.eval_clip):
            ap.error("--full-check-every needs --real-images and --eval-clip")
        full = subprocess_full_check(a.real_images, a.eval_clip, a.real_prefix, a.full_epochs)
    m = run_study(space, subprocess_generator(a.assets, a.preset or space.get("base_preset", "fara_like"), a.workers),
                  proxy.compute, a.real_clips, a.out, a.trials, a.clips, a.n_crops, a.lam, full,
                  a.full_check_every, a.seed, a.hardware)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
