import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import proxy  # noqa: E402


def _mk(root: Path, name: str, real: bool, width: float, n=40):
    d = root / name
    (d / "gt" if real else d).mkdir(parents=True)
    (d / ("video.mp4" if real else "clip.mp4")).write_bytes(b"")
    rows = [f"{i},1,0,0,{width + (i % 5)},{width},1,-1,-1" for i in range(1, n + 1)]
    (d / ("gt/gt.txt" if real else "gt.txt")).write_text("\n".join(rows))
    return d


def _sampler(shift_for):
    """Fake sampler; shift_for(video) gives the brightness offset of that clip's crops."""
    rng_np = np.random.default_rng(0)

    def sample(video, gt, n, rng):
        shift = shift_for(video)
        out = []
        for _ in range(min(n, len(gt))):
            crop = np.clip(rng_np.normal(100 + shift, 10, (32, 32, 3)), 0, 255).astype(np.uint8)
            out.append({"crop": crop, "luma": float(crop.mean()), "std": float(crop.std()), "width": 10.0,
                        "t": rng.random()})
        return out
    return sample


def _dirs(tmp_path, synth_width):
    real = [_mk(tmp_path, f"r{i}", True, 20) for i in range(4)]
    synth = [_mk(tmp_path, f"s{i}", False, synth_width) for i in range(4)]
    return real, synth


def test_identical_distributions_give_chance_auroc_and_zero_ks(tmp_path):
    real, synth = _dirs(tmp_path, 20)
    m = proxy.compute(real, synth, n_crops=200, seed=1, sampler=_sampler(lambda v: 0), extractor=None)
    assert 0.3 < m["auroc"] < 0.7
    assert m["size_ks"] == 0.0
    assert "kid" in m


def test_different_crops_and_sizes_are_detected(tmp_path):
    real, synth = _dirs(tmp_path, 60)
    m = proxy.compute(real, synth, n_crops=200, seed=1,
                      sampler=_sampler(lambda v: 0 if v.name == "video.mp4" else 80))
    assert m["auroc"] > 0.9
    assert m["size_ks"] == 1.0


def test_kid_from_features_zero_for_same_and_positive_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (200, 16))
    assert abs(proxy.kid_from_features(a, rng.normal(0, 1, (200, 16)))) < 0.05
    assert proxy.kid_from_features(a, rng.normal(1.0, 1, (200, 16))) > 0.1


def test_kid_uses_injected_extractor_and_none_on_failure(tmp_path):
    real, synth = _dirs(tmp_path, 20)
    rng = random.Random(0)
    by_r, _ = proxy._collect(real, 100, rng, _sampler(lambda v: 0))
    by_s, _ = proxy._collect(synth, 100, rng, _sampler(lambda v: 0))
    ext = lambda crops: np.stack([c.reshape(-1)[:8].astype(float) for c in crops])  # noqa: E731
    assert proxy.kid_of(by_r, by_s, 0, extractor=ext) is not None

    def boom(crops):
        raise RuntimeError("no network")
    assert proxy.kid_of(by_r, by_s, 0, extractor=boom) is None


def test_clip_files_layouts_and_error(tmp_path):
    r = _mk(tmp_path, "r", True, 10)
    s = _mk(tmp_path, "s", False, 10)
    assert proxy.clip_files(r)[0].name == "video.mp4"
    assert proxy.clip_files(s)[0].name == "clip.mp4"
    with pytest.raises(FileNotFoundError):
        proxy.clip_files(tmp_path)


def test_collect_keys_same_named_dirs_separately(tmp_path):
    import cv2  # noqa: F401
    dirs = []
    for s in ("setA", "setB"):
        d = tmp_path / s / "seq1"
        (d / "gt").mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"")
        (d / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
        dirs.append(d)
    by, _ = proxy._collect(dirs, 4, random.Random(0), lambda v, gt, q, rng: [1])
    assert len(by) == 2
