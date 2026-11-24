"""Real benchmark clips: listing and a fixed, seeded tune/holdout split (by sequence).

Layout: <root>/<set>/<seq>/{video.mp4, gt/gt.txt}. The split is stored in <root>/split.json and is
the single source of truth. Clips already in split.json keep their side forever; new clips are
assigned by a seeded hash, so adding data never moves a clip into or out of the holdout.

python -m eval.real_bench --root data/real_bench --split holdout
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SPLITS = ("tune", "holdout", "all")


def _is_clip(p: Path) -> bool:
    return p.is_dir() and (p / "video.mp4").exists() and (p / "gt" / "gt.txt").exists()


def _all_clips(root: Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(c for s in sorted(root.iterdir()) if s.is_dir() for c in s.iterdir() if _is_clip(c))


def _key(seed: int, name: str) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def make_split(names: list[str], seed: int = 0, tune_frac: float = 0.7, existing: dict | None = None) -> dict:
    """Deterministic split of sequence names. Existing assignments are kept."""
    existing = existing or {}
    tune = [n for n in existing.get("tune", []) if n in names]
    hold = [n for n in existing.get("holdout", []) if n in names]
    new = sorted((n for n in names if n not in tune and n not in hold), key=lambda n: _key(seed, n))
    if not tune and not hold:  # first creation: exact ratio, at least one per side when possible
        k = round(tune_frac * len(new))
        if len(new) >= 2:
            k = min(max(k, 1), len(new) - 1)
        tune, hold = new[:k], new[k:]
    else:  # later additions: threshold on the hash
        for n in new:
            (tune if int(_key(seed, n)[:8], 16) / 0xFFFFFFFF < tune_frac else hold).append(n)
    return {"seed": seed, "tune_frac": tune_frac, "tune": sorted(tune), "holdout": sorted(hold)}


def load_or_create_split(root, seed: int = 0, tune_frac: float = 0.7) -> dict:
    root = Path(root)
    names = [c.relative_to(root).as_posix() for c in _all_clips(root)]
    f = root / "split.json"
    existing = json.loads(f.read_text()) if f.exists() else None
    split = make_split(names, seed, tune_frac, existing)
    if existing is None or any(existing.get(k) != split[k] for k in ("tune", "holdout")):
        if names:
            root.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(split, indent=2) + "\n")
    return split


def list_clips(root, split: str = "all", seed: int = 0, tune_frac: float = 0.7) -> list[Path]:
    """Clip directories of `split` ('tune' | 'holdout' | 'all'), sorted. Writes split.json on first use."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    root = Path(root)
    if split == "all":
        return _all_clips(root)
    sp = load_or_create_split(root, seed, tune_frac)
    return [root / n for n in sp[split]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="data/real_bench")
    ap.add_argument("--split", choices=SPLITS, default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tune-frac", type=float, default=0.7)
    a = ap.parse_args(argv)
    clips = list_clips(a.root, a.split, a.seed, a.tune_frac)
    for c in clips:
        print(Path(c).relative_to(a.root).as_posix())
    print(f"{len(clips)} clips ({a.split})")


if __name__ == "__main__":
    main()
