"""Cheap realism objective for the generator optimiser (docs/ml-generator-loop.md 3.2).

compute(real_clip_dirs, synth_clip_dirs, n_crops, seed) -> {"auroc", "kid", "size_ks"}
  auroc   real-vs-synthetic crop classifier on held-out clips (0.5 = indistinguishable, lower is better)
  kid     Kernel Inception Distance on DINOv2 ViT-S/14 features of the same crops (None without torch)
  size_ks two-sample KS distance of the drone box width (0 = identical)
Real clip dir: video.mp4 + gt/gt.txt (fara layout). Synthetic clip dir: clip.mp4 + gt.txt.
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import realism as R  # noqa: E402


def clip_files(d) -> tuple[Path, Path]:
    """(video, gt) of a real or synthetic clip dir."""
    d = Path(d)
    for v, g in (("clip.mp4", "gt.txt"), ("video.mp4", "gt/gt.txt")):
        if (d / v).exists() and (d / g).exists():
            return d / v, d / g
    raise FileNotFoundError(f"{d}: no clip.mp4+gt.txt or video.mp4+gt/gt.txt")


def _collect(dirs, n_crops, rng, sampler):
    """-> (samples by clip name, pooled box widths)."""
    gts, widths = {}, []
    for d in dirs:
        v, g = clip_files(d)
        gt = R.load_gt(g)
        gts[str(Path(d).resolve())] = (v, gt)
        widths.extend(gt[:, 4].tolist())
    total = max(sum(len(g) for _, g in gts.values()), 1)
    by = {}
    for name, (v, gt) in gts.items():
        q = max(1, int(round(n_crops * len(gt) / total)))
        by[name] = sampler(v, gt, q, rng)
    return by, widths


def _feat(s) -> np.ndarray:
    """8x8 RGB thumbnail + luma + std of the crop. Width is left out on purpose (size_ks covers it)."""
    small = cv2.resize(s["crop"], (8, 8), interpolation=cv2.INTER_AREA).astype(np.float64).ravel() / 255.0
    return np.concatenate([small, [s["luma"] / 255.0, s["std"] / 255.0]])


def auroc_of(real_by, synth_by, rng: random.Random) -> float:
    rtr, rte, _ = R.split_samples(real_by, rng)
    str_, ste, _ = R.split_samples(synth_by, rng)
    tr_r, tr_s = R.balance(rtr, str_, rng)
    te_r, te_s = R.balance(rte, ste, rng)
    if min(len(tr_r), len(te_r)) < 5:
        return float("nan")
    X = lambda r, s: np.array([_feat(x) for x in r + s])  # noqa: E731
    y = lambda r, s: np.array([0] * len(r) + [1] * len(s), dtype=float)  # noqa: E731
    model = R.fit_logreg(X(tr_r, tr_s), y(tr_r, tr_s))
    return R.auc_ranks(model(X(te_r, te_s)), y(te_r, te_s))


def size_ks(real_w, synth_w) -> float:
    if not len(real_w) or not len(synth_w):
        return float("nan")
    return float(sps.ks_2samp(real_w, synth_w).statistic)


def kid_from_features(a: np.ndarray, b: np.ndarray, subsets: int = 20, subset_size: int = 100, seed: int = 0) -> float:
    """Unbiased KID (cubic polynomial kernel MMD^2, mean over random subsets)."""
    rng = np.random.default_rng(seed)
    m = min(subset_size, len(a), len(b))
    if m < 2:
        return float("nan")
    d = a.shape[1]
    out = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        k = lambda p, q: (p @ q.T / d + 1.0) ** 3  # noqa: E731
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        out.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                   - 2 * kxy.mean())
    return float(np.mean(out))


def dino_features(crops: list[np.ndarray]) -> np.ndarray:
    """DINOv2 ViT-S/14 CLS features of 32x32 RGB crops (upscaled to 224). Needs torch + a cached/online hub download."""
    import torch

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(crops), 64):
            batch = np.stack([cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC) for c in crops[i:i + 64]])
            t = (torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            feats.append(model(t.to(dev)).cpu().numpy())
    return np.concatenate(feats)


def kid_of(real_by, synth_by, seed: int = 0, extractor=None):
    """KID on DINOv2 features, or None when torch (or the model download) is unavailable."""
    if extractor is None:
        if importlib.util.find_spec("torch") is None:
            return None
        extractor = dino_features
    rc = [s["crop"] for c in real_by.values() for s in c]
    sc = [s["crop"] for c in synth_by.values() for s in c]
    if len(rc) < 2 or len(sc) < 2:
        return None
    try:
        v = kid_from_features(extractor(rc), extractor(sc), seed=seed)
    except Exception as e:  # no network for torch.hub, CUDA trouble ...
        print(f"[proxy] KID skipped: {e}", file=sys.stderr)
        return None
    return None if np.isnan(v) else v


def compute(real_clip_dirs, synth_clip_dirs, n_crops: int = 600, seed: int = 0, sampler=None, extractor=None) -> dict:
    """Cheap realism score of a synthetic batch vs real clips. sampler/extractor are injectable for tests."""
    sampler = sampler or R.sample_clip
    rng = random.Random(seed)
    real_by, real_w = _collect(real_clip_dirs, n_crops, rng, sampler)
    synth_by, synth_w = _collect(synth_clip_dirs, n_crops, rng, sampler)
    return {"auroc": auroc_of(real_by, synth_by, rng), "kid": kid_of(real_by, synth_by, seed, extractor),
            "size_ks": size_ks(real_w, synth_w)}
