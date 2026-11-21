"""Aggregate per-clip metrics by synthetic-generator knob (conditions.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def build(metrics_dir, clips_root):
    rows = []
    for mf in sorted(Path(metrics_dir).glob("*_metrics.json")):
        m = json.loads(mf.read_text())
        cf = Path(clips_root) / m["clip"] / "conditions.json"
        if cf.exists():
            rows.append((json.loads(cf.read_text()), m))
    knobs = sorted({k for c, _ in rows for k in c})
    md = [f"# Failure map ({len(rows)} clips)", ""]
    for k in knobs:
        vals = [(c[k], m) for c, m in rows if k in c]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v, _ in vals)
        if numeric and len({v for v, _ in vals}) > 3:
            arr = np.array([v for v, _ in vals], dtype=float)
            e1, e2 = np.quantile(arr, [1 / 3, 2 / 3])
            idx = np.digitize(arr, [e1, e2], right=True)
            lab = [f"low (<= {e1:.3g})", f"mid ({e1:.3g} .. {e2:.3g}]", f"high (> {e2:.3g})"]
            groups = {}
            for (_, m), i in zip(vals, idx):
                groups.setdefault(int(i), []).append(m)
            items = [(lab[i], groups[i]) for i in sorted(groups)]
        else:
            groups = {}
            for v, m in vals:
                groups.setdefault(str(v), []).append(m)
            items = sorted(groups.items())
        md += [f"## {k}", "", "| value | clips | mean F1 | mean IDF1 | mean recovery | ID switches |",
               "|---|---|---|---|---|---|"]
        for label, g in items:
            def mean(key):
                v = [x[key] for x in g if x.get(key) is not None]
                return float(np.mean(v)) if v else None
            sw = sum(int(x.get("id_switches") or 0) for x in g)
            md.append(f"| {label} | {len(g)} | {_fmt(mean('f1'))} | {_fmt(mean('idf1'))} | "
                      f"{_fmt(mean('recovery_rate'))} | {sw} |")
        md.append("")
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--clips-root", required=True)
    ap.add_argument("--out", default="failure_map.md")
    a = ap.parse_args(argv)
    text = build(a.metrics_dir, a.clips_root)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
