# Optimising synthetic-data generator parameters (brief 41, 2026-11-24)

**Question.** Can we tune ~10 realism knobs of our drone generator automatically, with a cheap proxy instead of a full YOLO training per trial? What does the literature say about methods, proxies, budgets and Colab?

**Sources.** Gemini via agy (gemini-4-argon-high), checked by Claude Sonnet. The agy run finished with status SUCCESS and its last line says web search = yes. Every arXiv id, year, number, repo and licence below was read on the primary source (arXiv abstract/HTML/PDF, `gh api repos/<o>/<r>` and the LICENSE file, Colab FAQ, Optuna docs). ✱ = Gemini was wrong, corrected here. UNVERIFIED = could not be read on a primary source; do not rely on it. Items Gemini invented were dropped. "pp" = percentage points.

## 1. Methods that optimise simulator parameters

| Method | arXiv, year | Optimises | Objective / optimiser | Budget (checked) | Code / licence |
|---|---|---|---|---|---|
| Learning to Simulate, Ruiz et al. | 1810.02513, **2018** ✱ (ICLR 2019) | Simulator parameter distribution | Validation reward on real data; REINFORCE | Gemini's "~600 episodes" UNVERIFIED (abstract has no numbers) | No code link on arXiv |
| Meta-Sim, Kar et al. | 1904.11621, 2019 | Scene-graph attributes via a neural net | MMD in feature space or task loss | Not stated in abstract | nv-tlabs/meta-sim: NVIDIA source-code licence, commercial use only with NVIDIA processors (LICENSE read) |
| Meta-Sim2, Devaranjan et al. | 2008.09092, 2020 | Scene structure (object counts, rules) | Unsupervised feature distance, REINFORCE | UNVERIFIED | nv-tlabs/meta-sim-structure: **no licence file** |
| AutoSimulate, Behl et al. | 2008.08424, 2020 | Simulator parameters | Differentiable approx. of the bilevel loss, 1 objective eval per step | Abstract: up to **50x faster**, **30x less data**, up to +8.7 % accuracy. Gemini's "10-20 iterations" UNVERIFIED | No code link |
| Neural-Sim, Ge et al. | 2207.11368, 2022 | NeRF render params (pose, zoom, light) | Detector loss, bilevel gradient | Not stated in abstract | gyhandy/Neural-Sim-NeRF: **MIT** (API) |
| BayRn, Muratore et al. | 2003.02471, 2020 | Domain-randomisation distribution | Bayesian optimisation on real-robot return | Gemini's "5 + 15 = 20 evals, 2-6 params" UNVERIFIED | famura/SimuRLacra: BSD-style LICENSE.txt (GitHub shows "Other") |
| Active Domain Randomization, Mehta et al. | 1904.04762, 2019 | Environment parameters | Discriminator reward, SVPG | Robot control, not vision | montrealrobotics/active-domainrand: **no licence file** |

Takeaway: published methods either need real-task rewards or hundreds of renders and gradients we do not have (non-differentiable Blender/UE). None is a drop-in for us.

## 2. Cheap proxies, measured against detector mAP

| Proxy | Evidence (primary source) | Notes |
|---|---|---|
| **CCDM** (Nam, Yeo, Kim), arXiv 2606.19817, v1 18 Jun 2026, v3 18 Nov 2026 | Spearman with YOLOv8m mAP, **19 candidate sets on VisDrone-DET, 20 on COCO** (Table 3). Classical global: KID 0.833, FID 0.889, MMD-RBF(CLIP) 0.853, MMD-RBF(DINO) 0.946 on VisDrone. Best CCDM: **0.957 VisDrone** (shared strata, MMD DINO), **0.976 COCO** ✱ (Gemini: 0.97/0.98 mixed up) | Abstract quotes 0.96 / 0.98. No code link found. Reference needs only 548 real val images on VisDrone |
| **SDQM** (Zenith et al.), arXiv 2510.06596, JEI 35(3) 2026 | One random split: Pearson **0.87**, Spearman **0.68** ✱ (Gemini: 0.82 / 0.65, 10-fold 0.78 +- 0.09: not found in the paper, UNVERIFIED). Baselines (Pearson): alpha-precision 0.45, beta-recall 0.59, MAUVE 0.57, SDQM 0.87 | github.com/ayushzenith/SDQM: MIT + US-government public-domain notice (LICENSE read) |
| Meta-Sim2 KID / AP table | Gemini's KID x10^3 0.066 -> 0.054 and AP 63.7 -> 67.0: UNVERIFIED. Meta-Sim Table 3 (KITTI car AP@0.5, moderate): grammar **63.7**, Meta-Sim with task loss **66.3-66.7** ✱ (Gemini's "73.9" is a different table: finetuned-on-real init, 72.7 -> 73.9) | Shows the generator gain is a few pp |
| **Real-vs-synthetic crop classifier AUROC** | **No published correlation with detector mAP found** by Gemini or by us. Claimed by Gemini only via ADR, which is robotics and reports no such number | Our plan's own heuristic |
| **Detector confidence on synthetic frames** | No published evidence either | Biased by what the detector was trained on |

## 3. Search budget and optimiser choice

- Optuna `TPESampler`: default `n_startup_trials` = 10 (random), `multivariate` is auto-on for single objective and "reported to outperform independent TPE"; the docs give **no** guidance on dimension or trial count (docs read).
- TuRBO is arXiv **1910.01739** ✱ (Gemini wrote 1910.01733 = an unrelated frame-theory paper). Its experiments use 12D-200D problems and **thousands** of evaluations; baselines are GP-TS, CMA-ES, BOBYQA, random search, **not TPE**. Gemini's claim that "TPE barely beats random search in the first 50 evals on 20D" is **not in the paper: dropped**.
- SAASBO, arXiv 2103.00349 (UAI 2021): sparse axis-aligned GP prior (BoTorch). The abstract gives no dimensions or budgets; Gemini's "50 evaluations, 3-6 dominant of 20-100" UNVERIFIED.
- BoTorch (MIT) and Optuna (MIT) both confirmed via `gh api`. Gemini's `facebookresearch/Ax` path is gone (404); not needed.
- Reasoning, not citation: at 10 dimensions and 30-60 trials a GP/TPE has little more than random search plus 10 startup trials; it will mainly find which 2-3 knobs matter.

## 4. Failure-driven (hard-example) generation

| Paper | Checked | Measured effect |
|---|---|---|
| SDRS, Sarkar, arXiv 2605.00832, 30 Mar 2026 | yes | dSprites accuracy 49.9 % -> 79.0 %; procedural segmentation mIoU 0.948 -> 0.998 (abstract) |
| Targeted hard samples, Li & Schoellig, arXiv 2412.04279, Dec 2024 | yes | Correct detection rate up to +20 % on ROBI (abstract). Gemini's "30 % faster" UNVERIFIED |
| A-Fast-RCNN, Wang et al., arXiv 1704.03414, CVPR 2017 | yes | +2.3 % mAP VOC07, **+2.6 %** VOC2012 ✱ (Gemini: +2.2) |
| DeceptionNet, Zakharov et al., arXiv 1904.02750, ICCV 2019 | id, year yes | Gemini's 95.8 % / 51.9 deg / 90.4 %: UNVERIFIED (abstract has no numbers) |
| HazardNet, Choe et al., arXiv 2303.07547, 2023 | id, year yes | Gemini's mAP50 numbers UNVERIFIED (abstract has none) |

Takeaway: failure-driven sampling is well supported in principle; the effect sizes we can verify are modest or from toy/pose tasks.

## 5. Colab and headless Blender

- Colab FAQ (read 2026-11-24): GPU and TPU types "vary over time"; free notebooks run **at most 12 h**; Pro+ supports background execution up to **24 h** with enough compute units; idle timeout length is not published; paid balance exhausted -> free-tier limits. Gemini's "free = T4, paid = T4/L4/A100" and "100 / 500 compute units per month" are **UNVERIFIED** (FAQ names no GPUs or unit amounts; the signup page is not readable without JavaScript).
- Headless Blender on Colab: repo ynshung/blender-colab exists, **MIT**, active (pushed 2026-09-16); not run by us. EEVEE needing a GL/EGL context on headless Linux is Gemini's claim, UNVERIFIED. Cycles `-b` with a GPU device is standard Blender CLI.

## What this means for docs/ml-generator-loop.md

1. **Optuna TPE, ~10 knobs, 30-60 trials: reasonable as a screening tool, not as a convergence promise.** Nothing we verified shows TPE converging in 10D at 50 trials; 10 of the trials are random startup. Use it to rank knobs and find a good-enough region, keep the AUROC/KID readout per knob, and do not claim "optimal". Keep `multivariate=True` (Optuna default).
2. **Proxy ranking by evidence:** best published = training-free feature distance **stratified by object metadata** (CCDM, Spearman 0.96 on a drone-view set, 19 sets) and a multi-metric score (SDQM, Pearson 0.87 on one split). Plain KID/FID were weaker (0.83-0.89, same paper). Crop-classifier AUROC and detector confidence have **no published validation**, so the plan's rule "trust the proxy only if Spearman >= 0.5 over full checks" is the right guard; raise it to >= 0.7 given CCDM reaches 0.96.
3. **Plan changes to consider:** (a) add a stratified KID: compute DINOv2/CLIP KID per drone-width bin (the existing `<15 / 15-30 / >30 px` bins) and average, plus the size KS term, instead of one global KID; (b) at least ~20 full-check points (not only every K-th best trial) so the correlation is estimable, since CCDM used 19-20 sets; (c) log SDQM-style pixel-intensity and box-size matches, they were the top predictors in SDQM; (d) prefer a **reduced space of 5-6 knobs first**, then widen; (e) do not budget on Colab GPU type or compute units until checked in the Colab UI (UNVERIFIED above); (f) CCDM/SDQM both come from small, young papers (2025-26), so treat them as hypotheses to test on our own bench.
