# ML loop for the randomized drone generator

Goal: the synthetic generators (2D `synth/`, Blender `synth3d/`, Unreal `synthue/`) tune their own knobs so that a detector + tracker trained on their clips does better on **real** drone video. Training and the cheap scoring run on Google Colab GPUs; Unreal rendering stays on the Windows PC.

Background and evidence: `docs/research/sim2real-recipe.md` (what helps, with numbers), `docs/research/open-source-assets-and-videos.md` (real datasets and licences), brief 41 (`docs/research/briefs/41-gemini-generator-optimisation.md`, optimisation methods, result in `docs/research/41-generator-optimisation.md` once checked).

## 0. The shared contract (all three parts use it)

```
params (dict of generator knobs)  ──▶  generator  ──▶  clips/<name>/{clip.mp4, gt.txt, conditions.json, yolo/}
                                                          │
real bench (eval/real_bench)  ─────────────────────────▶  scoring  ──▶  metrics.json
```

- **Params** are the same `--set knob=value` overrides that `synth/generate.py` (`sample_conditions`) and `synth3d` shot YAMLs already take. A *search space* file (`configs/genopt_space.yaml`) lists each knob with a type and range; the generator presets stay the source of default ranges.
- **Clip layout** is unchanged (MOT `gt.txt` 9 columns, `conditions.json`, YOLO set with class 0 = drone). The Unreal renderer must write the same layout (see `synthue/docs/06-automatisierung-und-mapping.md`).
- **Scoring** produces one `metrics.json` per evaluation with fixed keys: `proxy.auroc`, `proxy.kid`, `proxy.size_ks` (cheap), and when a full check ran `real.f1`, `real.precision`, `real.recall`, `real.idf1`, `real.id_switches`, `real.map50`, `real.fa_per_min`, plus `hardware`, `seconds`, `git_sha`.

## 1. Real benchmark (the yardstick)

| Step | File | What |
|---|---|---|
| 1.1 | `scripts/fetch_real_bench.py` | Download + convert **Halmstad** (CC0, verified) and **DUT Anti-UAV** tracking sequences (Apache-2.0 repo, verified) into `data/real_bench/<set>/<seq>/{video.mp4, gt/gt.txt}`. Only sets with a verified licence. Prints sizes first; `--dry-run` lists what it would fetch. |
| 1.2 | `eval/real_bench.py` | `list_clips(root, split)`: fixed, seeded split into `tune` (used by the optimiser) and `holdout` (only for the final report, never seen by the loop). Writes `data/real_bench/split.json`. |
| 1.3 | `eval/detect_map.py` | Detection-only mAP50 / mAP50-95 on real frames from `gt.txt` (sample every k-th frame), plus precision/recall/F1 at a fixed confidence, split by drone width (<15, 15–30, >30 px). Pure numpy, no Ultralytics `val` dependency on a dataset yaml. |
| 1.4 | `eval/run_pipeline.py` | Add `--tracker botsort` (default stays `simple`) so the loop can score the real demo tracker. |

Leak rule (LEARNINGS.md:23): no asset may be cut from a holdout clip. `real_bench.split.json` is the single source of truth; the asset pipeline refuses holdout clips.

## 2. Failure loop (decides WHAT to generate)

| Step | File | What |
|---|---|---|
| 2.1 | `eval/object_bins.py` | Per-object, per-frame match of predictions vs GT (IoU 0.5). For every GT box record: width px, speed px/frame, local contrast (box vs ring, from `realism.box_image_stats`), visible fraction (synth3d `visibility.csv` if present), near-crossing flag (another GT box within 2 widths), in-edge flag, plus clip-level knobs from `conditions.json`. Output `object_bins.csv` + recall / FP / ID-switch rate per bin. |
| 2.2 | `eval/failure_map.py` | Keep the clip-level table; add a section that reads `object_bins.csv` and ranks the worst bins (lowest recall, most ID switches) with counts, so the map is no longer only clip-level. |
| 2.3 | `synth/adaptive.py` | `weights_from_failures(object_bins.csv, preset) -> overrides`: turns the worst bins into new sampling ranges / choice probabilities for the matching knobs (`size_px`, `speed_mps`, `crossing_prob`, `weather`, `brightness`, `occlusion`, `birds`). Mix rule: **70 % original preset, 30 % failure-focused**, so the generator never collapses onto one corner. Writes a preset YAML `synth/presets/adaptive_<round>.yaml`. Same mapping table exports synth3d shot overrides. |

Run order per round: score current model on synthetic stress clips **and** on real `tune` clips → object bins → adaptive preset → generate N clips → retrain (Colab) → score again. Stop when the worst bin stops improving for 2 rounds.

## 3. Parameter optimiser (decides HOW it looks)

| Step | File | What |
|---|---|---|
| 3.1 | `configs/genopt_space.yaml` | Realism knobs only (not scenario mix): `motion_blur`, noise level, `jpeg_quality`, `haze_beta`, `brightness`, size distribution (mean/sd of log width), `shake_px`, tone, camouflage. Ranges from the presets. |
| 3.2 | `eval/proxy.py` | Cheap objective, minutes on a Colab T4: (a) real-vs-synthetic **crop classifier AUROC** on 64×64 drone crops (reuse `eval/realism.py` crops + logreg/CNN), (b) **KID** on DINOv2 features of the same crops (optional, needs torch; falls back to (a)), (c) two-sample KS distance of the drone-width distribution. Target: AUROC → 0.5, KID → 0. |
| 3.3 | `ml/genopt.py` | Optuna TPE study (SQLite storage, resumable on Colab). Each trial: sample params → generate a small batch with the 2D generator (e.g. 6 clips × 4 s) → `proxy.py` vs real `tune` crops → value = AUROC + λ·KS. Every K-th best trial (default K=10) runs the **full check**: `eval/train_value.py` short training (real + 5 % synthetic, rule 1 of the recipe) and scoring on real `tune` clips; the full-check F1 is logged as a user attribute so we can see whether the proxy tracks real accuracy. |
| 3.4 | `notebooks/genopt_colab.ipynb` | Colab driver: mount Drive, install, fetch real bench, run `ml/genopt.py` for N trials, then the failure loop round, then a final `holdout` report. Saves study DB + best params to Drive. |

The proxy is our heuristic (recipe §3 "cheap gate"). Its correlation with real F1 is **not measured yet**; step 3.3 logs exactly that, and the plan only trusts the proxy if the Spearman correlation over at least ~20 full checks is ≥ 0.7 (raised from 0.5 after the fact-check in `docs/research/41-generator-optimisation.md`: the best published training-free proxy reaches 0.957, plain KID 0.833).

## 4. How the parts overlap and the order of rounds

- One real bench and one `metrics.json` schema for all three; one search space shared by 2D, Blender and Unreal (knob names mapped in `synthue/docs/06`).
- Optimiser (3) first fixes realism on a neutral scenario mix; failure loop (2) then changes only the scenario mix with the realism knobs frozen. Alternating avoids the two fighting over the same knob. Knobs owned by each: realism → 3, scenario (`size_px` range, `speed`, `crossing_prob`, `weather`, `birds`, `occlusion`) → 2. `size_px` distribution shape belongs to 3, its focus window to 2.
- Rendering budget: 2D generator inside Colab (pure Python), Blender headless on Colab for synth3d batches, Unreal batches locally via `synthue` and uploaded to Drive.
- Every result row goes to `docs/RESULTS.md` with the hardware named.

## 5. Changes needed in existing code

| Where | Change |
|---|---|
| `requirements.txt` | add `scipy` (already imported by `eval/score.py`), `optuna`, `pyyaml`; optional `torch` + `timm`/DINOv2 in a separate `requirements-ml.txt` |
| `eval/run_pipeline.py` | `--tracker simple|botsort` |
| `eval/failure_map.py` | object-bin section |
| `synth/generate.py` | accept `--preset-file` path so adaptive presets need no copy into `synth/presets/` (if not already possible) |
| `notebooks/finetune_colab.ipynb` | stays; the new notebook does the loop |

## 6. Done when

- `python -m pytest -q` green with new unit tests for real_bench split, detect_map, object_bins, adaptive, proxy, genopt (fake generator).
- One real smoke run: 5 Optuna trials with the 2D generator on a tiny real subset, `metrics.json` written, study resumable.
- Honest limits stated in the log: correlation of proxy vs real F1 not measured until enough full checks have run.
